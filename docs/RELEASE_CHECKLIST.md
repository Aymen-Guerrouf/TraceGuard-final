# Release checklist

Use this checklist before publishing a TraceGuard update. It covers the app and
its existing artifacts; it does not prescribe changes to the model or source.

## Before pushing

- [ ] Review `git status` and confirm only intended files will be included.
- [ ] Confirm the current branch is the one intended for the release.
- [ ] Run `git diff --check` to catch whitespace errors.
- [ ] Review both unstaged and staged diffs; make sure unrelated or generated
  files are not included.
- [ ] Run the checks relevant to the change, and review their output. For
  changes to the app scoring path, run `python -m app.make_validation`.
- [ ] For input-handling changes, try a demo trace and representative pasted,
  uploaded, or batch input as applicable.
- [ ] If the scoring path changed, run the app consistency validation and confirm
  the app and frozen-bundle scores still agree.
- [ ] If model artifacts changed, verify that the configuration, threshold, and
  reported metrics match the artifacts being shipped.
- [ ] Confirm raw dataset files and local environment files are not staged.
- [ ] Check that documentation, screenshots, and examples still describe the
  behavior being released.
- [ ] If dependencies changed, verify the appropriate requirements file is
  updated and the app can be installed from it.
- [ ] Review the final diff, then commit and push the intended branch.

## After publishing

- [ ] Confirm the hosting service deployed the intended branch and entry point,
  `app/streamlit_app.py`.
- [ ] Open the deployed app and check that the main page loads and a demo trace
  can be scored.
- [ ] If batch scoring changed, upload a small valid batch and confirm the
  results can be downloaded.
- [ ] Check that displayed metrics, model details, and links are present and
  readable.
- [ ] If deployment or validation fails, record the failure and resolve it
  before announcing the release.
- [ ] Keep the previous known-good revision available so the deployment can be
  rolled back if a release causes a production issue.
