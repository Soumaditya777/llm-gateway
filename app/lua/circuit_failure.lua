-- Record a failed attempt. Opens the circuit at threshold or re-opens from half-open.
-- KEYS[1] = cb:{provider}:{model} hash
-- ARGV: now, failure_threshold, recovery_timeout, ttl_seconds
-- Returns {new_state, newly_opened}
local key = KEYS[1]
local now = tonumber(ARGV[1])
local threshold = tonumber(ARGV[2])
local recovery = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])

local state = redis.call('HGET', key, 'state')
if not state then
  redis.call(
    'HSET', key,
    'state', 'closed', 'failures', '0', 'opened_at', '0', 'retry_at', '0', 'half_open_inflight', '0'
  )
  state = 'closed'
end

local newly_opened = '0'
if state == 'half_open' then
  redis.call(
    'HSET', key,
    'state', 'open', 'opened_at', tostring(now), 'retry_at', tostring(now + recovery), 'half_open_inflight', '0'
  )
  state = 'open'
  newly_opened = '1'
elseif state == 'closed' then
  local failures = redis.call('HINCRBY', key, 'failures', 1)
  if failures >= threshold then
    redis.call(
      'HSET', key,
      'state', 'open', 'opened_at', tostring(now), 'retry_at', tostring(now + recovery), 'half_open_inflight', '0'
    )
    state = 'open'
    newly_opened = '1'
  end
end
redis.call('EXPIRE', key, ttl)
return {state, newly_opened}
