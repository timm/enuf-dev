#!/usr/bin/env luajit
-- vim: set et ts=2 sw=2 sts=2 cc=75 :
-- data : the simplest data model: Num, Sym, and tables of them
-- (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
collectgarbage"stop"                    -- see lib.lua
local _ENV = setmetatable({}, {__index=require"lib"}); setfenv(1, _ENV)
BIG = 1E32

-- Columns ----------------------------------------------------------------
Num = || -> {n=0, mu=0, m2=0}           -- enough for a mean and an sd
Sym = || -> {has={}}                    -- symbol -> how often it was seen
sd  = i -> i.n < 2 ? 0 : (i.m2/(i.n-1))^.5

function welford(i,v,    d) -- running mean, sd
  i.n += 1; d = v - i.mu; i.mu += d/i.n; i.m2 += d*(v - i.mu) end

-- Tables -----------------------------------------------------------------
function add(i,v) -- update a Sym, a Num or a Tbl with v; skips "?"
  if v == "?" then return i end
  if i.has then i.has[v] = (i.has[v] ?? 0) + 1
  elseif i.rows then
    push(i.rows,v)
    for at,col in ipairs(i.cols.all) do add(col, v[at]) end
  else welford(i,v) end
  return i end

function adds(t,i) -- add all of t to i (a new Num, if no i)
  i = i ?? Num(); for _,x in ipairs(t) do add(i,x) end; return i end

function Tbl(names,    i,y) -- Upper=Num; end + or - = y, ! class, X skip
  i = {rows={}, cols={names=names, x={}, y={}, klass=nil,
       all=map(names, s -> s:find"^%u" ? Num() : Sym())}}
  for at,s in ipairs(names) do
    y = s:match"[-+!X]$"
    if !y then push(i.cols.x, at) end
    if y=="!" then i.cols.klass = at end
    if y=="+" || y=="-" then
      push(i.cols.y, {at=at, goal=y=="-" ? 0 : 1}) end end
  return i end

function read(file,    src,i) -- a table, from a csv file
  src = csv(file); i = Tbl(src())
  for r in src do add(i,r) end; return i end

clone = |i,rows| -> adds(rows ?? {}, Tbl(i.cols.names)) -- same columns

-- Bins -------------------------------------------------------------------
-- Up to "bins" equal-frequency {lo,hi}s, from -BIG to BIG; skips "?".
function discretize(t,bins,    out,step,lo,was)
  t = sort(keep(t, v -> v != "?"))
  out, step, lo, was = {}, max(1, floor(#t/bins)), -BIG, t[1]
  for j = 1+step, min(#t, 1 + step*(bins-1)), step do
    if t[j] != was then
      push(out, {lo=lo, hi=t[j]}); lo,was = t[j],t[j] end end
  push(out, {lo=lo, hi=BIG}); return out end

function xbins(tbl,bins,    out,has,t) -- {at,lo,hi} of each bin of each x
  out = {}
  for _,at in ipairs(tbl.cols.x) do
    has = tbl.cols.all[at].has
    if has then for x in pairs(has) do push(out, {at=at, lo=x, hi=x}) end
    else
      t = discretize(map(tbl.rows, r -> r[at]), bins ?? 5)
      for _,b in ipairs(t) do b.at = at; push(out,b) end end end
  return out end

-- Is x the symbol lo, or lo <= x < hi? Unknowns are never in.
within = |x,b| -> x != "?" && (b.lo==b.hi ? x==b.lo : b.lo<=x && x<b.hi)

-- Distance ---------------------------------------------------------------
z    = |i,v| -> max(-3, min(3, (v - i.mu)/(sd(i) + 1e-32)))
norm = |i,v| -> v=="?" ? v : 1/(1 + exp(-1.7*z(i,v)))   -- v to 0..1

-- Combine the gap(x) of each x into one distance, 0..1 (p=2: Euclidean).
minkowski = |t,gap,p| -> (sum(t, x -> gap(x)^(p ?? 2))/#t)^(1/(p ?? 2))

-- Distance of row's y values to the ideal (0 to minimize; 1 to maximize).
disty = |i,row,p| -> minkowski(i.cols.y,
          y -> abs(norm(i.cols.all[y.at], row[y.at]) - y.goal), p)

function win(tbl,    ds,lo,mu) -- row -> 100 if good as best; 0 if mean
  ds = sort(map(tbl.rows, r -> disty(tbl,r))); lo,mu = ds[1],mean(ds)
  return r -> 100*(mu - disty(tbl,r))/(mu - lo + 1e-32) end

-- Validate ---------------------------------------------------------------
-- Model from a few train labels; the best of the test rows it ranks top.
function validate(tbl,train,test,maker,score,label,check,    lab,model,top)
  lab   = clone(tbl, take(train, label ?? 45)) -- all we know of y, so far
  model = maker(lab)
  top   = take(sort(test, r -> score(model,r)), check ?? 5)   -- x only
  adds(top,lab)                                -- label those few as well
  return model, least(top, r -> disty(lab,r)) end

-- Tests ------------------------------------------------------------------
function test_num() -- A Num's mean and sd match the textbook answer.
  local i = adds{2,4,4,4,5,5,7,9}
  assert(i.n==8 && round(i.mu*1000)==5000 && round(sd(i)*1000)==2138) end

function test_sym() -- A Sym counts its symbols; "?" is skipped.
  local has = adds({"a","a","a","b","?"}, Sym()).has
  assert(has.a==3 && has.b==1 && !has["?"]) end

function test_tbl() -- Names say which columns are x, which are y goals.
  local t = read(EG); local name = at -> t.cols.names[at]
  say(map(t.cols.x, name)); say(map(t.cols.y, y -> name(y.at)))
  assert(#t.rows==398 && #t.cols.x==4)
  assert(table.concat(map(t.cols.y, y -> y.at..y.goal)) == "607181") end

function test_cuts() -- Bins run -BIG to BIG; each starts as the last ends.
  local t = {"?"}; for i = 1,100 do push(t,i) end
  local bins = discretize(t,4); say(map(bins, b -> b.lo..".."..b.hi))
  assert(#bins==4 && bins[1].lo==-BIG && bins[4].hi==BIG)
  for i = 2,4 do assert(bins[i-1].hi == bins[i].lo) end end

function test_disty() -- Sort by distance to ideal; print best and worst.
  local t = read(EG); local rows = sort(t.rows, r -> disty(t,r))
  for _,j in ipairs{1,2,#rows-1,#rows} do
    print(("  %.2f "):format(disty(t,rows[j])), unpack(rows[j])) end
  assert(0 <= disty(t,rows[1]) && disty(t,rows[#rows]) <= 1)
  assert(disty(t,rows[1]) < disty(t,rows[#rows])) end

function test_win() -- The best row wins 100; the average win is 0.
  local t = read(EG); local wins = sort(map(t.rows, win(t)))
  assert(round(wins[#wins])==100 && round(mean(wins))==0) end

cli(_ENV)
return _ENV
