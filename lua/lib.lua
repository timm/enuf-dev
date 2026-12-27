#!/usr/bin/env luajit
-- vim: set et ts=2 sw=2 sts=2 cc=75 :
-- lib : tricks that know nothing about tables or settings
-- (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
-- Needs a recent LuaJIT: x -> x+1, a ? b : c, a ?? b, +=, !=, &&.
-- In each file, new names go to _ENV, not _G (in LuaJIT, that takes a
-- setfenv). Names not there are sought in the file named by __index.
-- LuaJIT 2.1.1795877850 can crash if it collects garbage while parsing a
-- file with many "f = x -> ..." lines. So each file stops the collector
-- before its requires; and cli, called last in each file, restarts it.
collectgarbage"stop"
local _ENV = setmetatable({}, {__index=_G}); setfenv(1, _ENV)

abs,ceil,exp,floor = math.abs, math.ceil, math.exp, math.floor
max,min,rand,sqrt  = math.max, math.min, math.random, math.sqrt
push,seed          = table.insert, math.randomseed

-- Text to data -----------------------------------------------------------
BOOL   = {True=true, False=false}
trim   = s -> s:match"^%s*(.-)%s*$"
coerce = s -> tonumber(s) ?? BOOL[s] ?? trim(s)
home   = s -> (s:gsub("^~", os.getenv"HOME"))

function cells(s,    u) -- "a, 1" -> {"a", 1}
  u = {}
  for x in (trim(s)..","):gmatch"([^,]*)," do push(u, coerce(x)) end
  return u end

function csv(f,    src) -- iterate over the non-blank lines of file f
  src = io.lines(home(f))
  return || -> do
    for s in src do if s:find"%S" then return cells(s) end end end end

-- Lists ------------------------------------------------------------------
function map(t,f,    u) -- f(x) of each x; drops any nils
  u = {}; for _,x in ipairs(t) do u[#u+1] = f(x) end; return u end

function sum(t,f,    n) -- of f(x), or of x
  n = 0; for _,x in ipairs(t) do n += f ? f(x) : x end; return n end

function least(t,f,    lo,out,n) -- the x with the smallest f(x)
  lo = 1/0
  for _,x in ipairs(t) do n = f(x); if n < lo then lo,out = n,x end end
  return out end

function sort(t,f,    u) -- a sorted copy; by f(x), if there is an f
  u = map(t, x -> {f ? f(x) : x, x})
  table.sort(u, |a,b| -> a[1] < b[1])
  return map(u, p -> p[2]) end

function shuffle(t,    u,j) -- a shuffled copy
  u = take(t, #t)
  for i = #u,2,-1 do j = rand(i); u[i],u[j] = u[j],u[i] end; return u end

take  = |t,n| -> table.move(t, 1, min(n,#t), 1, {})
keep  = |t,f| -> map(t, x -> f(x) ? x : nil)
mean  = |t,f| -> sum(t,f) / (#t + 1e-32)
mid   = t -> t[(#t>>1) + 1]             -- the median, if t is sorted
round = x -> floor(x + .5)
say   = t -> print("  "..table.concat(map(t,tostring), " "))
lt    = |x,y| -> x <  y
le    = |x,y| -> x <= y

function bisect(t,x,lt,    lo,hi,m) -- how many of sorted t are < x (or <=)
  lt = lt ?? _ENV.lt; lo,hi = 0,#t
  while lo < hi do
    m = (lo+hi) >> 1; if lt(t[m+1],x) then lo = m+1 else hi = m end end
  return lo end

-- Experiments ------------------------------------------------------------
xval = |t,repeats,ways| -> coroutine.wrap(|| -> do -- each (train,test)
  ways = ways ?? 2
  for r = 1,repeats ?? 5 do
    seed(r); t = shuffle(t)
    for way = 1,ways do
      local train,test = {},{}
      for i,x in ipairs(t) do push(i % ways == way-1 ? test : train, x) end
      coroutine.yield(train,test) end end end)

function many(the,    cmd,opts,out) -- print, sorted, one(f) of each csv
  opts,out = "",{}
  for k,v in pairs(the) do opts ..= (" -%s '%s'"):format(k,v) end
  cmd = "find -L '%s' -name '*.csv' -print0 | xargs -0 -P %s -I{} "
        .."luajit %s %s -file {} -one || echo fail"
  cmd = cmd:format(home(the.dir), the.jobs, arg[0], opts)
  for s in io.popen(cmd):lines() do
    assert(s != "fail", "some file crashed; see above")
    push(out, tonumber(s)); io.stderr:write"." end   -- nil: file skipped
  out = sort(out); io.stderr:write"\n"
  for i,x in ipairs(out) do
    io.write(("%4s"):format(x), i%10==0 || i==#out ? "\n" : "") end
  print("\n  n "..#out..table.concat(map({10,25,50,75},
        p -> " q"..p.." "..out[floor(#out*p/100) + 1])))
  return out end

-- Control ----------------------------------------------------------------
function settings(s,    u) -- from the "  -key  text = default" lines of s
  u = {}
  for k,v in s:gmatch"\n  %-(%w+)[^=\n]*=%s*(%S+)" do u[k] = coerce(v) end
  return u end

-- -x runs test_x (-all: each, bar moot); -key value sets the.key; -h.
-- Does nothing if the file calling this was loaded by a require.
function cli(env,    file,the,egs,args,k)
  collectgarbage"restart"
  file = debug.getinfo(2,"S").source:sub(2)
  if file != arg[0] then return end
  the, egs = rawget(env,"the") ?? {}, {}
  for s in io.lines(file) do
    local k,doc = s:match"^function test_(%w+)%b() *%-%- (.*)"
    if k then push(egs, {k=k, doc=doc, go=env["test_"..k]}) end end
  args = #arg > 0 ? take(arg,#arg) : {"-h"}
  while args[1] do
    k = table.remove(args,1):gsub("^%-+","")
    if k=="h" then
      print(rawget(env,"help") ?? "")
      for _,e in ipairs(egs) do print(("  -%-9s%s"):format(e.k,e.doc)) end
    elseif k=="all" then
      for _,e in ipairs(egs) do             -- moot is slow
        if e.k != "moot" then print("\n# "..e.k); e.go() end end
    elseif k=="one" then print(env.one(the.file))
    elseif rawget(env,"test_"..k) then env["test_"..k]()
    elseif type(the[k])=="boolean" then the[k] = !the[k]
    elseif the[k] != nil && args[1] then
      the[k] = coerce(table.remove(args,1))
    else io.stderr:write("unknown -",k," (try -h)\n"); os.exit(1) end end
  end

-- Tests ------------------------------------------------------------------
EG   = "~/gits/moot/optimize/misc/auto93.csv"      -- a small example file

function test_coerce() -- Strings become numbers or bools; else, stripped.
  local got = map({"1","2.5","True"," a ","?"}, coerce); say(got)
  assert(table.concat(map(got,tostring),",") == "1,2.5,true,a,?") end

function test_csv() -- Print the first rows of a csv; numbers are numbers.
  local rows = {}; for row in csv(EG) do push(rows,row) end
  for i = 1,3 do say(rows[i]) end
  assert(#rows == 399 && type(rows[2][1]) == "number") end

function test_shuffle() -- A shuffled copy has the same items; t is as was.
  local t = {0,1,2,3,4,5,6,7,8,9}; seed(1)
  local str = t -> table.concat(t," "); local was,u = str(t), shuffle(t)
  say(t); say(u)
  assert(str(t)==was && str(sort(u))==was && str(u) != was) end

function test_bisect() -- Finds the leftmost place; or, if le, rightmost.
  local t = {1,3,3,3,7}
  assert(table.concat(map({0,3,5,9}, x -> bisect(t,x)), " ") == "0 1 4 5")
  assert(bisect(t,3,le) == 4) end

function test_xval() -- Splits are near-halves that hold each row once.
  local t,n = {},0; for i = 1,21 do t[i] = i end
  for train,test in xval(t,5) do
    n += 1; assert(abs(#train - #test) <= 1)
    for _,x in ipairs(test) do push(train,x) end
    assert(table.concat(sort(train)," ") == table.concat(t," ")) end
  assert(n == 10) end

function test_settings() -- Each "  -key  text = default" is one setting.
  local the = settings"demo\n  -bins  how many = 5\n  -file  where = a.csv"
  assert(the.bins == 5 && the.file == "a.csv") end

cli(_ENV)
return _ENV
