# Working together on the group version

Repository: https://github.com/TihomiraMiteva/Jugo-IBCS-Rule-Checker-GROUP-VERSION

This is the separate team development copy of Jugo-IBCS-Rule-Checker. The initial project files were copied from the original repository's main branch at commit `7942efefb26600075eec87f26064fafd81ba90fe` on 10 December 2026. Project code and models are unchanged at setup; the group title, this guide and the pull-request template are additions. Team agreements from the portfolio remain excluded.

## Branches

| Branch | Purpose |
|---|---|
| `main` | Stable project version |
| `develop` | Combine and test the group's changes |
| `work/tihomira` | Tihomira's work |
| `work/toan` | Toan's work |
| `work/bright` | Bright's work |
| `work/isak` | Isak's work |
| `work/burak` | Burak's work |
| `work/noud` | Noud's work |

Named branches are convenient starting points, not separate access permissions. Tihomira must invite each person's GitHub account under **Settings → Collaborators**, and each person must accept the invitation before cloning or pushing to this private repository. Invitations are intentionally left for the owner.

## Start working

Install Git, then clone once. Replace `work/toan` below with your branch from the table:

```bash
git clone https://github.com/TihomiraMiteva/Jugo-IBCS-Rule-Checker-GROUP-VERSION.git
cd Jugo-IBCS-Rule-Checker-GROUP-VERSION
git fetch origin
git switch --track origin/work/toan
```

If the branch already exists locally, use `git switch work/toan` instead. Set up Python and the Chrome extension using the main README and QUICKSTART.md.

Before a new work session, bring in the latest combined work:

```bash
git switch work/toan
git pull --ff-only
git fetch origin
git merge origin/develop
```

If a merge reports conflicts, resolve them in the affected files and commit the resolution before continuing.

## Save and share changes

```bash
git status
git add path/to/changed-file.py
git commit -m "Describe the change"
git push origin work/toan
```

Use the actual changed paths with `git add`; review `git status` before committing. Keep credentials, private `.env` files, virtual environments, caches and large raw dataset exports out of commits. The repository already has a `.gitignore` for these files.

On GitHub, open **Pull requests → New pull request**. Choose **base: develop** and **compare: work/toan**, describe the change and how you checked it, then ask a group member to review. After review and testing, merge the pull request into `develop`. Keep the reusable member branch, then merge `origin/develop` into it before your next task. Longer tasks can use an extra branch such as `feature/toan-chart-detection`, created from `develop`.

When a combined version is ready, open a pull request from `develop` into `main`. These are workflow conventions; branch names alone do not enforce review requirements.

## Checks

For Python or rule-engine changes:

```bash
python -m pytest tests -q
```

For extension popup changes, also run:

```bash
node tests/popup-smoke.cjs
```

For model or screenshot-processing changes, include representative chart examples, false positives and missed detections in the pull request. Keep generated-data scores separate from performance on real websites.
