-- Atomic dual token-bucket acquisition (requests + tokens) for one team.
-- KEYS[1] = rl:{team_id} hash
-- ARGV: now, req_capacity, req_refill_per_sec, req_cost, tok_capacity, tok_refill_per_sec, tok_cost, ttl_seconds
-- Returns {allowed, req_tokens, tok_tokens, req_retry_seconds, tok_retry_seconds} as strings.
local key = KEYS[1]
local now = tonumber(ARGV[1])
local req_cap = tonumber(ARGV[2])
local req_rate = tonumber(ARGV[3])
local req_cost = tonumber(ARGV[4])
local tok_cap = tonumber(ARGV[5])
local tok_rate = tonumber(ARGV[6])
local tok_cost = tonumber(ARGV[7])
local ttl = tonumber(ARGV[8])

local data = redis.call('HMGET', key, 'req_tokens', 'tok_tokens', 'ts')
local req_tokens = tonumber(data[1])
local tok_tokens = tonumber(data[2])
local ts = tonumber(data[3])
if req_tokens == nil or tok_tokens == nil or ts == nil then
  req_tokens = req_cap
  tok_tokens = tok_cap
  ts = now
end

local elapsed = now - ts
if elapsed < 0 then elapsed = 0 end
req_tokens = req_tokens + elapsed * req_rate
if req_tokens > req_cap then req_tokens = req_cap end
tok_tokens = tok_tokens + elapsed * tok_rate
if tok_tokens > tok_cap then tok_tokens = tok_cap end

local req_ok = req_tokens >= req_cost
local tok_ok = tok_tokens >= tok_cost
local allowed = 0
if req_ok and tok_ok then
  allowed = 1
  req_tokens = req_tokens - req_cost
  tok_tokens = tok_tokens - tok_cost
end

redis.call('HSET', key, 'req_tokens', tostring(req_tokens), 'tok_tokens', tostring(tok_tokens), 'ts', tostring(now))
redis.call('EXPIRE', key, ttl)

local req_retry = 0
if not req_ok then
  if req_rate > 0 then req_retry = (req_cost - req_tokens) / req_rate end
end
local tok_retry = 0
if not tok_ok then
  if tok_rate > 0 then tok_retry = (tok_cost - tok_tokens) / tok_rate end
end

return {
  tostring(allowed),
  tostring(req_tokens),
  tostring(tok_tokens),
  tostring(req_retry),
  tostring(tok_retry),
}
