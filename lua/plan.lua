#!/usr/bin/env luajit
-- vim: set et ts=2 sw=2 sts=2 cc=75 :
collectgarbage"stop"                    -- see lib.lua
local _ENV = setmetatable({}, {__index=require"data"}); setfenv(1, _ENV)
help = [[
plan : label a few random rows, find the few x ranges where good rows
       live, use those ranges to pick the best of the rest.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: luajit plan.lua [OPTIONS] [COMMANDS]         (read left to right)

OPTIONS:
  -file    csv data  = ~/gits/moot/optimize/misc/auto93.csv
  -repeats train:test splits       = 5
  -bins    bins per numeric column = 5
  -top     bins in a model         = 4
  -label   train rows to label     = 45
  -check   test rows to label      = 5
  -dir     many csv files, for -moot = ~/gits/moot/optimize
  -jobs    processes, for -moot    = 8

COMMANDS:]]
the = settings(help)

-- Learn ------------------------------------------------------------------
-- The "top" bins whose rows fall furthest below the mean distance to best.
function bestBins(bins,tbl,top,    ds,mu,d)
  bins = map(bins, b -> {at=b.at, lo=b.lo, hi=b.hi, w=0})
  ds   = map(tbl.rows, r -> disty(tbl,r)); mu = mean(ds)
  for i,r in ipairs(tbl.rows) do
    d = ds[i] - mu
    for _,b in ipairs(bins) do
      if within(r[b.at],b) then b.w += d end end end
  return take(sort(bins, b -> b.w), top ?? 4) end

-- Sum of the weights of the bins that row is in; lower is better.
score = |bins,r| -> sum(bins, b -> within(r[b.at],b) ? b.w : 0)

-- Main -------------------------------------------------------------------
function show(tbl,bins) -- each bin's weight, column name and range
  for _,b in ipairs(bins) do
    print(("  %6.2f  %10s : %s"):format(b.w ?? 0, tbl.cols.names[b.at],
          b.lo==b.hi ? tostring(b.lo) : b.lo.." .. "..b.hi)) end end

function wins(file,repeats,    tbl,all,w,out,bins,best,maker)
  tbl = read(file); w = win(tbl)       -- w is the oracle: it sees every y
  all,out = xbins(tbl,the.bins),{}     -- x values only: no labels used
  maker   = lab -> bestBins(all,lab,the.top)
  for train,test in xval(tbl.rows, repeats ?? 20) do
    bins,best = validate(tbl,train,test,maker,score,the.label,the.check)
    push(out, round(w(best))) end
  return sort(out),tbl,bins end

one = file -> mid((wins(file, the.repeats)))   -- median win on one file

-- Tests ------------------------------------------------------------------
function test_xbins() -- Each known x value sits in just one bin.
  local t = read(the.file); local bins = xbins(t,the.bins); show(t,bins)
  for _,r in ipairs(t.rows) do for _,at in ipairs(t.cols.x) do
    assert(#keep(bins, b -> b.at==at && within(r[at],b))
           == (r[at]=="?" ? 0 : 1)) end end end

function test_best() -- The best bins, if we could label every row.
  local t = read(the.file)
  local bins = bestBins(xbins(t,the.bins), t, the.top); show(t,bins)
  assert(bins[1].w < 0) end            -- the best bin beats the mean row

function test_main() -- Learn bins on -file; report wins over the splits.
  local ws,t,bins = wins(the.file,the.repeats)
  show(t,bins); say(ws); print("  win",mid(ws)); assert(mid(ws) > 0) end

function test_moot() -- Median win of every csv under -dir.
  assert(mid(many(the)) > 50) end

cli(_ENV)
return _ENV
