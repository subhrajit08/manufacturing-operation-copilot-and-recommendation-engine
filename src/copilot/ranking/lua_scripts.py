"""Atomic Redis Lua script for O(log N + M) top-K multi-signal re-ranking."""

RANK_OK_LUA = """
local mt_fc_key = KEYS[1]
local fc_key = KEYS[2]

local fetch_m = tonumber(ARGV[1])
local top_k = tonumber(ARGV[2])
local in_stock_only = tonumber(ARGV[3]) == 1
local has_max_cost = tonumber(ARGV[4]) >= 0
local max_cost = tonumber(ARGV[4])
local prefer_low_mttr = tonumber(ARGV[5]) == 1
local preferred_cat = ARGV[6]

local ids = redis.call('ZREVRANGE', mt_fc_key, 0, fetch_m - 1)
if #ids == 0 then
    ids = redis.call('ZREVRANGE', fc_key, 0, fetch_m - 1)
end
if #ids == 0 then
    return {}
end

local scored = {}
for _, cid in ipairs(ids) do
    local fields = redis.call(
        'HMGET',
        'cand:' .. cid,
        'title', 'category', 'part_number', 'urgency', 'fix_rate', 'mttr_min', 'stock', 'cost'
    )
    if fields[1] then
        local title = fields[1]
        local category = fields[2] or ''
        local part_number = fields[3] or ''
        local urgency = tonumber(fields[4]) or 0
        local fix_rate = tonumber(fields[5]) or 0
        local mttr_min = tonumber(fields[6]) or 180
        local stock = tonumber(fields[7]) or 0
        local cost = tonumber(fields[8]) or 0

        local keep = true
        if in_stock_only and stock <= 0 then
            keep = false
        end
        if keep and has_max_cost and cost > max_cost then
            keep = false
        end

        if keep then
            local mttr_eff = math.max(0.0, 1.0 - (mttr_min / 180.0))
            local stock_bonus = (stock > 0) and 0.05 or 0.0
            local score = 0.45 * urgency + 0.35 * fix_rate + 0.20 * mttr_eff + stock_bonus
            if prefer_low_mttr then
                score = score + 0.10 * mttr_eff
            end
            if preferred_cat ~= '' and category == preferred_cat then
                score = score + 0.08
            end
            table.insert(scored, {
                candidate_id = cid,
                title = title,
                category = category,
                part_number = part_number,
                urgency = urgency,
                fix_rate = fix_rate,
                mttr_min = mttr_min,
                stock = stock,
                cost = cost,
                score = math.floor(score * 1000000 + 0.5) / 1000000,
            })
        end
    end
end

table.sort(scored, function(a, b)
    if a.score == b.score then
        return a.candidate_id < b.candidate_id
    end
    return a.score > b.score
end)

local out = {}
local limit = math.min(#scored, top_k)
for i = 1, limit do
    out[i] = cjson.encode(scored[i])
end
return out
"""
