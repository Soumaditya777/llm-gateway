-- Idempotently settle a pending budget reservation with actual token usage.
-- KEYS[1] = reservation hash
-- KEYS[2] = budget hash
-- KEYS[3] = expirations zset
-- ARGV: actual_tokens, now, reservation_id
-- Returns {applied, status, spent, reserved, actual_tokens}
local resv_key = KEYS[1]
local budget_key = KEYS[2]
local exp_key = KEYS[3]
local now = tonumber(ARGV[2])

local spent = tonumber(redis.call('HGET', budget_key, 'spent') or '0')
local reserved = tonumber(redis.call('HGET', budget_key, 'reserved') or '0')

local status = redis.call('HGET', resv_key, 'status')
if not status then
  return {'-1', 'missing', tostring(spent), tostring(reserved), '0'}
end
if status ~= 'pending' then
  local existing_actual = tonumber(redis.call('HGET', resv_key, 'actual') or '0')
  return {'0', status, tostring(spent), tostring(reserved), tostring(existing_actual)}
end

local amount = tonumber(redis.call('HGET', resv_key, 'amount') or '0')
local actual = tonumber(ARGV[1])
if actual < 0 then actual = 0 end

local new_reserved = reserved - amount
local new_spent = spent + actual
redis.call('HSET', budget_key, 'spent', tostring(new_spent), 'reserved', tostring(new_reserved))
redis.call('HSET', resv_key, 'status', 'reconciled', 'actual', tostring(actual), 'settled_at', tostring(now))
redis.call('ZREM', exp_key, ARGV[3])

return {'1', 'reconciled', tostring(new_spent), tostring(new_reserved), tostring(actual)}
