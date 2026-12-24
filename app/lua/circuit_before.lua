-- Circuit breaker admission check (single-key, atomic transitions).
-- KEYS[1] = cb:{provider}:{model} hash
-- ARGV: now, failure_threshold, recovery_timeout, half_open_max_calls, ttl_seconds
-- Returns {state, decision, retry_after_seconds}
local key = KEYS[1]
local now = tonumber(ARGV[1])
local threshold = tonumber(ARGV[2])
local recovery = tonumber(ARGV[3])
local max_calls = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'state', 'failures', 'opened_at', 'retry_at', 'half_open_inflight')
local state = data[1]
if not state then
  redis.call(
    'HSET', key,
    'state', 'closed', 'failures', '0', 'opened_at', '0', 'retry_at', '0', 'half_open_inflight', '0'
  )
  redis.call('EXPIRE', key, ttl)
  return {'closed', 'allowed', '0'}
end

if state == 'closed' then
  return {'closed', 'allowed', '0'}
elseif state == 'open' then
  local retry_at = tonumber(data[4] or '0')
  if now >= retry_at then
    redis.call('HSET', key, 'state', 'half_open', 'half_open_inflight', '1')
    return {'half_open', 'allowed', '0'}
  end
  local wait = retry_at - now
  if wait < 1 then wait = 1 end
  return {'open', 'denied', tostring(wait)}
else
  local inflight = tonumber(data[5] or '0')
  if inflight < max_calls then
    redis.call('HINCRBY', key, 'half_open_inflight', 1)
    return {'half_open', 'allowed', '0'}
  end
  return {'half_open', 'denied', '1'}
end
