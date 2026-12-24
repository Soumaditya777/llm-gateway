-- Reconcile the token bucket with actual usage after a request completes.
-- Positive delta refunds unused reserved tokens; negative delta charges overage.
-- KEYS[1] = rl:{team_id} hash
-- ARGV: now, tok_capacity, tok_refill_per_sec, delta, ttl_seconds
local key = KEYS[1]
local now = tonumber(ARGV[1])
local tok_cap = tonumber(ARGV[2])
local tok_rate = tonumber(ARGV[3])
local delta = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'req_tokens', 'tok_tokens', 'ts')
local req_tokens = tonumber(data[1])
local tok_tokens = tonumber(data[2])
local ts = tonumber(data[3])
if req_tokens == nil or tok_tokens == nil or ts == nil then
  req_tokens = tok_cap
  tok_tokens = tok_cap
  ts = now
end
local elapsed = now - ts
if elapsed < 0 then elapsed = 0 end
tok_tokens = tok_tokens + elapsed * tok_rate
if tok_tokens > tok_cap then tok_tokens = tok_cap end

tok_tokens = tok_tokens + delta
if tok_tokens > tok_cap then tok_tokens = tok_cap end

redis.call('HSET', key, 'req_tokens', tostring(req_tokens), 'tok_tokens', tostring(tok_tokens), 'ts', tostring(now))
redis.call('EXPIRE', key, ttl)
return tostring(tok_tokens)
