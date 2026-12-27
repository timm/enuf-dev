#!/usr/bin/env luajit
-- vim: set et ts=2 sw=2 sts=2 cc=75 :
collectgarbage"stop"                    -- see lib.lua
local _ENV = setmetatable({}, {__index=require"data"}); setfenv(1, _ENV)
help = [[
classify : bin the x values; grow many small trees, each on half the
           rows and a few columns; let the leaves a row reaches vote.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: luajit classify.lua [OPTIONS] [COMMANDS]     (read left to right)

OPTIONS:
  -file    csv data             = ~/gits/moot/classify/diabetes.csv
  -repeats train:test splits    = 5
  -cuts    bins per x column    = 16
  -voters  how many trees       = 30
  -cap     train rows per class = 200
  -test    test rows per split  = 1000
  -dir     many csv files       = ~/gits/moot/classify
  -jobs    processes, for -moot = 8

COMMANDS:]]
the = settings(help)
collectgarbage"stop"; auc = require"stats".auc

-- Bins -------------------------------------------------------------------
MISSING = -1                -- the bin label of "?"; real labels are > 0

-- Column scales; a function row -> {at=label}; rows as {x=labels, y=y}.
function binned(tbl,rows,y,cuts,    all,scale,bins)
  all,scale = {},{}
  for _,at in ipairs(tbl.cols.x) do
    all[at], scale[at] = {}, tbl.cols.all[at].has ? 1 : 1/(cuts-1) end
  for _,b in ipairs(xbins(tbl,cuts)) do push(all[b.at],b) end
  local function label(v,bs) -- which of this column's bins holds v?
    for i,b in ipairs(bs) do if within(v,b) then return i end end
    return MISSING end
  bins = r -> do local u = {}
                 for at,bs in pairs(all) do u[at] = label(r[at],bs) end
                 return u end
  return scale, bins,
         map(rows, r -> y(r) != "?" ? {x=bins(r), y=y(r)} : nil) end

gap = |a,b,s| -> a==b ? 0                          -- same; both unknown
                 : a==MISSING || b==MISSING ? 1    -- one unknown: far
                 : min(1, abs(a-b)*s)

-- A function: distance of two binned rows, over some {at,scale} columns.
function distb(cols,p,    n) -- minkowski as one loop: twice as fast
  p,n = p ?? 2,#cols
  return |u,v| -> do
    local d = 0
    for i = 1,n do local c = cols[i]; d += gap(u[c.at],v[c.at],c.s)^p end
    return (d/n)^(1/p) end end

-- Trees ------------------------------------------------------------------
-- Split at the median distance to a random pole, till "stop" are left.
function tree(its,dist,stop,leaf,    pole,ds,cut,near,far)
  if #its > stop then
    pole = its[rand(#its)].x
    ds   = map(its, it -> dist(pole,it.x)); cut = mid(sort(ds))
    near,far = {},{}
    for i,it in ipairs(its) do push(ds[i] < cut ? near : far, it) end
    if #near > 0 then
      return {pole=pole, cut=cut, near=tree(near,dist,stop,leaf),
                                  far =tree(far, dist,stop,leaf)} end end
  return {leaf=leaf(its)} end

-- Many trees, each on half of its and sqrt(n) columns (favoring w).
-- Returns a function: binned row -> the leaves it reaches.
function forest(scale,its,stop,leaf,w,voters,    cols,trees)
  cols,trees = {},{}
  for at,s in pairs(scale) do push(cols, {at=at, s=s}) end
  for i = 1,voters ?? 30 do
    local dist = distb(take(sort(cols, c -> -rand()^(w ? 1/w[c.at] : 1)),
                            ceil(sqrt(#cols))))
    trees[i] = {dist=dist, root=tree(take(shuffle(its), max(1, #its>>1)),
                                     dist, stop, leaf)} end
  return u -> map(trees, t -> do
    local n = t.root
    while !n.leaf do n = t.dist(n.pole,u) < n.cut ? n.near : n.far end
    return n.leaf end) end

-- Learn ------------------------------------------------------------------
function perClass(rows,n,key,    seen,k) -- shuffled; at most n per class
  seen = {}
  return map(shuffle(rows), r -> do
    k = key ? key(r) : 0; seen[k] = (seen[k] ?? 0) + 1
    return seen[k] <= n ? r : nil end) end

function share(its,    out) -- {class = its fraction of its}
  out = {}
  for _,it in ipairs(its) do out[it.y] = (out[it.y] ?? 0) + 1/#its end
  return out end

function classify(tbl,rows,y,cap,cuts,voters,    scale,bins,its,leaves)
  y = y ?? (r -> r[tbl.cols.klass])
  rows = perClass(rows ?? tbl.rows, cap ?? 200, y)
  scale,bins,its = binned(tbl, rows, y, cuts ?? 16)
  leaves = forest(scale, its, 4, share, nil, voters)
  return r -> do                       -- row -> {class = votes}
    local out = {}
    for _,leaf in ipairs(leaves(bins(r))) do
      for k,v in pairs(leaf) do out[k] = (out[k] ?? 0) + v end end
    return out end end

-- Main -------------------------------------------------------------------
function one(file,    tbl,at,aucs) -- mean AUC, %; nil if there is no class
  tbl = read(file); at = tbl.cols.klass; aucs = {}
  if !at then return nil end
  for train,test in xval(tbl.rows, the.repeats) do
    local votes = classify(tbl, train, nil, the.cap, the.cuts, the.voters)
    local got,all = {},{}
    for _,r in ipairs(take(test, the.test)) do
      if r[at] != "?" then
        push(got, {v=votes(r), k=r[at]}); all[r[at]] = 1 end end
    local each = {}                    -- one class vs the rest
    for c in pairs(all) do
      push(each, auc(map(got, g -> {score=g.v[c] ?? 0, want=g.k==c}))) end
    push(aucs, mean(each)) end
  return round(100*mean(aucs)) end

-- Tests ------------------------------------------------------------------
function test_binned() -- Each x gets a small integer; "?" gets MISSING.
  local t = read(the.file)
  local _,_,its = binned(t, t.rows, r -> 0, the.cuts)
  say(t.rows[1]); say(map(t.cols.x, at -> its[1].x[at]))
  for _,it in ipairs(its) do
    for _,v in pairs(it.x) do assert(v >= MISSING) end end end

function test_classify() -- AUC, as a percent, on -file, over the splits.
  local a = one(the.file); say{a,the.file}; assert(a > 50) end

function test_moot() -- AUC of every csv under -dir.
  assert(mid(many(the)) > 50) end

cli(_ENV)
return _ENV
