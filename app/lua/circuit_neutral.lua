-- Neutral outcome (e.g. client disconnect, non-retryable 4xx): never trips the
-- breaker, but frees a half-open probe slot so another request may probe.
-- KEYS[1] = cb:{provider}:{model} hash
-- ARGV: ttl_seconds
local key = KEYS[1]
local state = redis.call('HGET', key, 'state')
if not state then
  return 'closed'
end
if state == 'half_open' then
  local inflight = tonumber(redis.call('HGET', key, 'half_open_inflight') or '0')
  if inflight > 0 then
    redis.call('HINCRBY', key, 'half_open_inflight', -1)
  end
end
redis.call('EXPIRE', key, tonumber(ARGV[1]))
return state
