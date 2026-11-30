# Demo video script (about 4 minutes)

Record the browser full screen in 1080p (OBS, or Windows `Win+Alt+R` / macOS `Cmd+Shift+5`) and
speak while you work. Prepare before recording:
- project **Orchard demo** (label `apple`) with 3 MinneApple test images you have not annotated,
- a folder with 3–4 of your own photos of cats/dogs and 3–4 photos of litter (bottles, cans),
- the Models tab of the apple project already has a trained model version.
Rehearse once.

| Time | Show | Say (in your own words) |
|---|---|---|
| 0:00 | An orchard image | "Drawing instance masks by hand is slow. This image has about 40 apples, that's 40 polygons." |
| 0:15 | Projects page → **New project** `Pets`, labels `cat, dog` → upload your pet photos | "DenseLabel works for any images. I create a project and type my own classes; each label name is also the prompt for the model." |
| 0:35 | Open a pet photo → choose label `cat` → **G** | "AI Suggest runs SAM 3 locally on the GPU and proposes every cat." |
| 0:50 | **A** accept, switch label to `dog` → **G** → accept | "Same for dogs. Accept with one key." |
| 1:05 | Quickly: project `Litter` (`bottle, can`), one photo, **G** | "And a completely different domain, litter, without any training." |
| 1:20 | Open **Orchard demo** image → **G** | "Now a dense scene." Point at the review queue. |
| 1:35 | Click the least certain proposal → **X**; another → **A**; **Shift+A** | "Least certain proposals come first; I reject what's wrong, for example apples on the back row, and accept the rest at once." |
| 2:00 | **S** click tool on a missed apple → **Enter**; Shift+click to fix a mask | "A missed apple takes one click with SAM 2.1, a negative click removes a leaf from a mask." |
| 2:15 | **P** polygon on one apple; **Ctrl+Z** | "Manual tools and undo are always there." |
| 2:25 | **D** | "Done, the next image opens." |
| 2:30 | **Models** tab: model versions, AI models panel, compare models result | "From finished images I can fine-tune a project model in the app, and compare all models on my own labels. On our test split SAM 3 reached mask AP 0.32, the COCO model 0.20 and the fine-tuned model 0.18." |
| 3:00 | **Export** tab → Download ZIP → open it (images/, annotations/instances.json, labels/, data.yaml) and the provenance.csv link | "Export as COCO and YOLO together with the images. Every AI proposal keeps its history, so I can see what was accepted, corrected or rejected." |
| 3:20 | **Statistics** tab, then `docs/RESULTS.md` user-study table | "In our user study, AI assistance cut the time per apple by 68 percent: 1.3 instead of 4.2 seconds, with three participants, so the numbers are indicative." |
| 3:45 | Terminal with `docker compose up` | "Everything runs locally with one command, no cloud API." |
