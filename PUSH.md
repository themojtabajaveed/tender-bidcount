# For the driver: create the private repo and push

The archive is a working tree, not a git repository, because the history would have carried the
55 MB of derived tables that were deliberately left out. Three commands:

```
cd tender-bidcount-pack
git init -q -b main
git -c user.name="Mojtaba Javeed Siddiqui" -c user.email="themojtabajaveed@users.noreply.github.com" \
    add -A && git -c user.name="Mojtaba Javeed Siddiqui" \
    -c user.email="themojtabajaveed@users.noreply.github.com" commit -q -F COMMIT_MESSAGE.txt
gh repo create themojtabajaveed/tender-bidcount --private --source=. --push
```

`COMMIT_MESSAGE.txt` holds the commit subject and body. Author and committer must both be
Mojtaba Javeed Siddiqui with his GitHub noreply address; there must be no Co-Authored-By
trailer.

Suggested description: "Forecast how many bids a UK public tender will attract, from the
notice alone at publication."

Before flipping it public, note that `RESULTS.md` records a correction to an earlier claim
about the missing CPV code. The current text is the accurate one; an older summary that says
CPV missingness is the model's main limitation is out of date.
