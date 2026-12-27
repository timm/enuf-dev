#!/usr/bin/env luajit
-- vim: set et ts=2 sw=2 sts=2 cc=75 :
collectgarbage"stop"                    -- see lib.lua
local _ENV = setmetatable({}, {__index=require"classify"})
setfenv(1, _ENV)
help = [[
regress : classify's trees, with two changes: columns that predict y
          get more say; each leaf answers with its nearest row's y.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: luajit regress.lua [OPTIONS] [COMMANDS]      (read left to right)

OPTIONS:
  -file    csv data           = ~/gits/moot/optimize/misc/auto93.csv
  -repeats train:test splits  = 5
  -cuts    bins per x column  = 16
  -voters  how many trees     = 30
  -cap     train rows         = 1000
  -rows    rows sampled per file = 1000
  -dir     many csv files     = ~/gits/moot/optimize
  -jobs    processes, for -moot = 8

COMMANDS:]]
the = settings(help)

-- Learn ------------------------------------------------------------------
-- Correlation ratio, 0..1: how much of y's variance column "at" explains.
function weight(its,at,    all,g,m2)
  all,g,m2 = Num(),{},0
  for _,it in ipairs(its) do
    g[it.x[at]] = add(g[it.x[at]] ?? Num(), it.y); add(all,it.y) end
  for _,num in pairs(g) do m2 += num.m2 end
  return max(0, 1 - m2/(all.m2 + 1e-32)) end

function regress(tbl,y,rows,cap,cuts,voters,    w,top,cols,near,leaves)
  rows = perClass(rows ?? tbl.rows, cap ?? 1000)
  local scale,bins,its = binned(tbl, rows, y, cuts ?? 16)
  w,top,cols = {},0,{}
  for at in pairs(scale) do
    w[at] = weight(its,at) + 1e-3; top = max(top,w[at]) end
  for at,s in pairs(scale) do push(cols, {at=at, s=s*sqrt(w[at]/top)}) end
  near   = distb(cols)
  leaves = forest(scale, its, 16, t -> take(shuffle(t),16), w, voters)
  return r -> do                       -- row -> its guessed y
    local u = bins(r)
    return mean(leaves(u),
                leaf -> least(leaf, it -> near(it.x,u)).y) end end

-- Main -------------------------------------------------------------------
function one(file,    tbl,y,errs) -- MAE / MAE of guessing the mean, as a %
  seed(1); tbl = read(file)
  tbl = clone(tbl, take(shuffle(tbl.rows), the.rows))
  y,errs = r -> disty(tbl,r), {}
  for train,test in xval(tbl.rows, the.repeats) do
    local guess = regress(tbl, y, train, the.cap, the.cuts, the.voters)
    local mu    = mean(train,y)
    push(errs, mean(test, r -> abs(guess(r) - y(r)))
               / (mean(test, r -> abs(mu - y(r))) + 1e-32)) end
  return round(100*mean(errs)) end

-- Tests ------------------------------------------------------------------
function test_weight() -- How much each x says about distance to ideal.
  local t = read(the.file)
  local _,_,its = binned(t, t.rows, r -> disty(t,r), the.cuts)
  for _,at in ipairs(t.cols.x) do
    local w = weight(its,at); assert(0 <= w && w <= 1)
    print(("  %.2f  %s"):format(w, t.cols.names[at])) end end

function test_regress() -- MAE / MAE(mean), as a percent, on -file.
  local m = one(the.file); say{m,the.file}; assert(m < 100) end

function test_moot() -- MAE / MAE(mean) of every csv under -dir.
  assert(mid(many(the)) < 100) end

cli(_ENV)
return _ENV
