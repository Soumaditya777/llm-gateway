-- Atomically reserve team budget for a request and register its expiry.
-- All keys share the {team_id} hash tag so the script is Redis Cluster safe.
-- KEYS[1] = budget:{team}:{period} hash
-- KEYS[2] = budget:{team}:resv:{reservation_id} hash
-- KEYS[3] = budget:{team}:expirations zset
-- ARGV: reservation_id, amount, budget_limit, now, expires_at, team_id, period, budget_ttl, resv_ttl
-- Returns {allowed, spent, reserved, available, status}
local budget_key = KEYS[1]
local resv_key = KEYS[2]
local exp_key = KEYS[3]
local resv_id = ARGV[1]
local amount = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local now = tonumber(ARGV[4])
local expires_at = tonumber(ARGV[5])

local spent = tonumber(redis.call('HGET', budget_key, 'spent') or '0')
local reserved = tonumber(redis.call('HGET', budget_key, 'reserved') or '0')

local existing = redis.call('HGET', resv_key, 'status')
if existing then
  return {'0', tostring(spent), tostring(reserved), tostring(limit - spent - reserved), 'duplicate_' .. existing}
end

local available = limit - spent - reserved
if amount > available then
  return {'0', tostring(spent), tostring(reserved), tostring(available), 'budget_exceeded'}
end

if amount < 0 then amount = 0 end

local new_reserved = reserved + amount
redis.call('HSET', budget_key, 'spent', tostring(spent), 'reserved', tostring(new_reserved))
redis.call('EXPIRE', budget_key, tonumber(ARGV[8]))

redis.call(
  'HSET', resv_key,
  'team_id', ARGV[6],
  'period', ARGV[7],
  'amount', tostring(amount),
  'status', 'pending',
  'created_at', tostring(now),
  'expires_at', tostring(expires_at),
  'actual', '0'
)
redis.call('EXPIRE', resv_key, tonumber(ARGV[9]))

redis.call('ZADD', exp_key, expires_at, resv_id)
redis.call('EXPIRE', exp_key, tonumber(ARGV[8]))

return {'1', tostring(spent), tostring(new_reserved), tostring(available - amount), 'reserved'}
