-- Record a successful attempt. Closes the circuit when probing half-open.
-- KEYS[1] = cb:{provider}:{model} hash
-- ARGV: now, ttl_seconds
local key = KEYS[1]
local state = redis.call('HGET', key, 'state')
if not state then
  return 'closed'
end
if state == 'half_open' then
  redis.call(
    'HSET', key,
    'state', 'closed', 'failures', '0', 'half_open_inflight', '0', 'opened_at', '0', 'retry_at', '0'
  )
elseif state == 'closed' then
  redis.call('HSET', key, 'failures', '0')
end
redis.call('EXPIRE', key, tonumber(ARGV[2]))
return redis.call('HGET', key, 'state')
