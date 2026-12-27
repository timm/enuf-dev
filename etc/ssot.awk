# one setting, one place. Run: gawk -f etc/ssot.awk *.py
# A path is each learner's own input, not a shared setting: skip those.
# `cap` is the one real exception, and it is a bug: classify means "per
# class" (200), regress means "overall" (1000). Rename one and this goes.
BEGIN { ok = "^(cap)$" }
/^  -[a-z]+ .*=/ { k = substr($1,2); v = $NF
  if (k ~ ok || v ~ /\//) next
  else if (!(k in V)) { V[k] = v; W[k] = FILENAME }
  else if (V[k] != v) bad[k] = "-" k " is " V[k] " (" W[k] ") and " v " (" FILENAME ")"
  else                dup[k] = "-" k " repeated in " W[k] ", " FILENAME " (all " v ")" }
END { for (k in bad) { print bad[k]; n++ }
      for (k in dup) if (!(k in bad)) print dup[k]
      print "ssot: " length(V) " settings, " n+0 " disagree"
      exit n > 0 }
