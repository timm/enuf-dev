#!/usr/bin/env luajit
-- vim: set et ts=2 sw=2 sts=2 cc=75 :
collectgarbage"stop"                    -- see lib.lua
local _ENV = setmetatable({}, {__index=require"lib"}); setfenv(1, _ENV)
help = [[
stats : say when two lists of numbers are too alike to tell apart;
        rank many lists; score a ranking against the truth.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: luajit stats.lua [OPTIONS] [COMMANDS]        (read left to right)

OPTIONS:
  -cliff   small effect, for Cliff's delta       = 0.195
  -conf    95% confidence, Kolmogorov-Smirnov    = 1.36

COMMANDS:]]
the = settings(help)

-- Same -------------------------------------------------------------------
-- Cliff's delta, 0..1: how one-sided are x,y pairs? Needs sorted lists.
cliffs = |xs,ys| -> abs(sum(xs, x -> bisect(ys,x) + bisect(ys,x,le) - #ys))
                    / (#xs * #ys)

function ks(xs,ys,    gap,d) -- largest gap between two sorted lists' cdfs
  gap = v -> abs(bisect(xs,v,le)/#xs - bisect(ys,v,le)/#ys)
  d   = max(gap(least(xs, v -> -gap(v))), gap(least(ys, v -> -gap(v))))
  return d / ((#xs + #ys) / (#xs * #ys))^.5 end

function same(xs,ys,cliff,conf) -- a small, or not significant, difference?
  xs,ys = sort(xs),sort(ys)
  return cliffs(xs,ys) <= (cliff ?? .195)
         || ks(xs,ys) <= (conf ?? 1.36) end

-- Rank -------------------------------------------------------------------
function rank(d,cliff,conf,    out,pool,r,ks) -- {name=nums} -> {name=rank}
  out,pool,r,ks = {},{},1,{}                 -- 1 = lowest median
  for k in pairs(d) do push(ks,k) end
  for _,k in ipairs(sort(ks, k -> mid(sort(d[k])))) do
    if #pool > 0 && !same(pool,d[k],cliff,conf) then r += 1; pool = {} end
    for _,x in ipairs(d[k]) do push(pool,x) end
    out[k] = r end
  return out end

function auc(pairs,    yes,no) -- chance a wanted outscores an unwanted
  yes = map(pairs, p -> p.want ? p.score : nil)
  no  = sort(map(pairs, p -> p.want ? nil : p.score))    -- ties: half
  return sum(yes, s -> bisect(no,s) + bisect(no,s,le))
         / (2 * #yes * #no + 1e-32) end

-- Tests ------------------------------------------------------------------
gauss = |mu,sd| -> mu + sd * sqrt(-2*math.log(1 - rand()))
                          * math.cos(2*math.pi*rand())

function gausses(mu,sd,    t) -- fifty of them
  t = {}; for i = 1,50 do t[i] = gauss(mu,sd) end; return t end

function test_same() -- Same as a slightly noisy copy; not a shifted one.
  seed(1); local a = gausses(10,2)
  assert(same(a, a, the.cliff, the.conf))
  assert(same(a, map(a, x -> x + gauss(0,.1)), the.cliff, the.conf))
  assert(!same(a, map(a, x -> x + 3), the.cliff, the.conf)) end

function test_rank() -- Four treatments, two of them alike: three ranks.
  seed(1)
  local r = rank({a=gausses(10,1), b=gausses(10.1,1), c=gausses(15,1),
                  d=gausses(20,1)}, the.cliff, the.conf)
  say{r.a, r.b, r.c, r.d}
  assert(r.a==1 && r.b==1 && r.c==2 && r.d==3) end

function test_auc() -- Perfect ranking: 1; reversed: 0; all ties: .5.
  local go = f -> auc(map({0,1,2,3,4,5,6,7,8,9},
                          s -> {score=f(s), want=s>5}))
  assert(go(s -> s)==1 && go(s -> -s)==0 && go(s -> 1)==.5) end

cli(_ENV)
return _ENV
