# one setting, one place. Run: gawk -f etc/ssot.awk *.py
BEGIN { ok = "^(dir|file|cap|rows)$" }   # differ per learner, on purpose
/^  -[a-z]+ .*=/ { k = substr($1,2); v = $NF
  if (k ~ ok)         next
  else if (!(k in V)) { V[k] = v; W[k] = FILENAME }
  else if (V[k] != v) bad[k] = "-" k " is " V[k] " (" W[k] ") and " v " (" FILENAME ")"
  else                dup[k] = "-" k " repeated in " W[k] ", " FILENAME " (all " v ")" }
END { for (k in bad) { print bad[k]; n++ }
      for (k in dup) if (!(k in bad)) print dup[k]
      print "ssot: " length(V) " settings, " n+0 " disagree"
      exit n > 0 }
