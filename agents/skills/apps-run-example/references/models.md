# Models

`download_models.py <example>` reads every `model.path` of the config `configure.py` wrote and
downloads each missing package to that path, under `staged-apps/models/`. It prints
`present` or `downloaded` with the path. It exits 0 only when every package is there.

The source of each package is the entry of the example's `tests/test-scope.yaml` whose `file`
has the same file name. The script passes the keys of those entries to
`scripts/download_models.sh --model <key>`, which downloads them with `sima-cli`. For an RF-DETR
backbone, the script also gets the decoder package that must sit next to it, and for
EfficientSAM3 the text encoder package.

## Use another model

Set the path of a package that `test-scope.yaml` lists, then download it:

```bash
$PY $S/configure.py <example> --set model.path=../../../../../models/<file> ...
$PY $S/download_models.py <example>
```

A relative path starts at the config's folder, so `../../../../../models/` is
`staged-apps/models/`. Set `model.id` and `model.labels` too when the README says that they
depend on the model. For a list of models, name the entry, such as `model[1].path`.

## Failures

| Error | What to do |
|---|---|
| `test-scope.yaml has no model with the file name` | Run the command in the README's `Prepare the Model`. When you add a model to an example, add it to `test-scope.yaml`. |
| `sima-cli was not found` | Report it. `sima-cli` is a prerequisite. |
| a login or permission error from `sima-cli` | Ask the user to run `sima-cli login`. |

The end-to-end tests download their own copy to `models/` in the repository.

## Other files

A README section such as `Prepare the Memory Bank` or `Prepare the Gallery` makes a file the run
reads. Run its commands from `staged-apps/`, as written.
