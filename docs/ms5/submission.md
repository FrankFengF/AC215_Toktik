# MS5 final submission: what is left and how to do it

Written 2026-12-13 by Kaiyuan, who is travelling. Everything below can be done without him.

**Deadlines.** Showcase 12/14, 9:00–15:00. Everything in the course portal by **12/15 22:00 ET**:
no late submissions, no extensions (course Milestone 5 page).

**What is ready**

| Deliverable | Where | State |
|---|---|---|
| Blog post (M5.8) | [`docs/ms5/blog/`](blog/): `index.qmd` (751 words), `cover.jpg`, `demo.png`, `architecture.png` | Done. Passes the course site's own check (`scripts/check_projects.py` of Harvard-IACS/AC215-Projects): no problems. `src/architecture.html` is only the diagram's source, not part of the page. |
| Video (M5.7) | release [`ms5-video`](https://github.com/FrankFengF/AC215_Toktik/releases/tag/ms5-video): `ScriptCue_MS5_presentation.mp4` | 5:40, 1080p MP4 (course: about 6 min, MP4, at least 720p). |
| Repository (M5.6) | `main` | The course grades the `main` branch. |

The blog goes on the course's projects site, https://harvard-iacs.github.io/AC215-Projects/, not on
Medium: this term each team adds its page with one pull request
([how](https://harvard-iacs.github.io/AC215-Projects/submit.html)).

## 1. Before the blog pull request (Frank, as the repository owner)

- [x] Merge the pull request that adds this file (it also sets the blog's video link).
- [x] **Make this repository public**: Settings → General → Danger Zone → Change repository
      visibility → Public. The blog links to the code and to the video release, and the course
      requires both to open without signing in (a private repository shows readers a 404). A basic
      scan of the whole git history on 2026-12-12 found no `.env`, key files or key-like strings;
      have a look yourself before switching.
- [x] Open both links in a private browser window:
      https://github.com/FrankFengF/AC215_Toktik and
      https://github.com/FrankFengF/AC215_Toktik/releases/tag/ms5-video
- [ ] Everyone agrees to publish the page, and checks their name and GitHub username under
      `author` in [`blog/index.qmd`](blog/index.qmd) (Frank Feng / FrankFengF, Kaiyuan Huang /
      MyssH, Nate Hu / NateHu203, Krystal Qiu / krystalqjx). Kaiyuan has agreed. Fix anything in
      `index.qmd` on `main` first.
- [ ] Optional: the Acknowledgments name the TF only as "Javier"; add the full name if you want.

## 2. The blog pull request to the course site (one teammate, from their own fork)

One team, one pull request. Whoever opens it must be reachable until staff merge it: changes
during review are pushed to the same branch of **their** fork, and nobody else can push there.
Do not open a second pull request for the same folder (the course check fails on it).

```bash
gh repo fork Harvard-IACS/AC215-Projects --clone
cd AC215-Projects
git checkout -b add-scriptcue
mkdir -p projects/ac215-fall-2026/scriptcue
# only these four files; not src/
cp ../AC215_Toktik/docs/ms5/blog/{index.qmd,cover.jpg,demo.png,architecture.png} \
   projects/ac215-fall-2026/scriptcue/
git add projects/ac215-fall-2026/scriptcue
git commit -m "Add ScriptCue (AC215 Fall 2026)"
git push -u origin add-scriptcue
```

Then open the "Compare & pull request" link that GitHub prints (or the fork's page) so the course's
pull request template loads, into `main` of Harvard-IACS/AC215-Projects:

- **Project:** ScriptCue
- **Folder:** `projects/ac215-fall-2026/scriptcue/`
- Put an x in each checklist box only once it is true (repository public, everyone agreed, the
  *Check pull request* workflow passed).

If *Check pull request* fails, open its Details, fix, and push to the same branch. A passing check
does not publish the page: staff review and merge it, and it goes live a few minutes later at
https://harvard-iacs.github.io/AC215-Projects/projects/ac215-fall-2026/scriptcue/ (the same pattern
as the published Mirror page).

## 3. Course portal, by 12/15 22:00 ET

The Milestone 5 page lists four things; it does not name the portal (Canvas is the only portal the
course site links to).

- [ ] GitHub repository link: https://github.com/FrankFengF/AC215_Toktik (`main`)
- [ ] Video file: the MP4 from the `ms5-video` release
- [ ] Blog post link: the published page above. If staff have not merged the pull request by the
      deadline, ask them whether the pull request's link will do.
- [ ] Self and peer review forms: each of us fills in our own.

Questions for staff: ac215harvard@gmail.com (course home page). Worth asking: which portal, whether
the video is the file or a link, and the blog link if the page is not merged in time.

## 4. Changing things later

- Blog pull request still under review: edit `projects/ac215-fall-2026/scriptcue/` in the fork and
  push to the same branch.
- Page already published: Sync fork on GitHub, then `git checkout main && git pull`,
  `git checkout -b update-scriptcue`, change the folder, and open a new pull request.
- Keep `docs/ms5/blog/` here in step with what you change there.
