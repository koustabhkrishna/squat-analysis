# Squat Check: How I Used AI

Submission for the AI squat analysis assignment. Prepared 9 December 2026. Written from the project journal.

## Who and what

I am a product manager with rusty Python and used one AI assistant (Claude) for the whole build. No other AI tool was used. I worked mostly by voice and text. The assistant wrote nearly all the code, and I decided scope, tested everything, and checked results against the video.

## What I delegated

- Writing the Python code, one complete file at a time, which I copied in.
- Reading the reference PDF and drafting the skill file with page citations.
- Explaining errors and suggesting fixes.
- Keeping a project journal of decisions and mistakes.

## What I did myself

- Set the customer and the scope (a MoSCoW pass: three must-haves, hip drive as a should, the rest cut).
- Ran every script and the app, and watched the output videos frame by frame.
- Made the calls on thresholds and wording, including refusing rules I thought were over-engineered.
- Set up Python, the pose model and Git, and pushed the repository.
- Screen-recorded the assignment's common sample, cropped it to the video area and ran it through the app. Made mirrored copies of two clips to test lifters facing right, and re-ran every video after each fix.

## What I inspected

I did not trust printed numbers. I watched each annotated video and compared it with what the script said. Several of the problems below were found that way, not by the assistant.

## One meaningful mistake caught and corrected (the main one)

**The back angle check refused a clean video, and the cause was in the assistant's rule.**

- On the bare-bar clip the shoulder was clearly visible, yet the app said "cannot assess" for every rep (the shoulder "moved" 30% to 35% of torso length against a 15% limit).
- I asked why a clearly visible shoulder was refused. My screenshots showed the shoulder dot sitting correctly on the shoulder.
- The cause: the rule measured how far the dot moved on the screen, so it counted the lifter's real up and down movement as wobble. The 15% limit had been set early and never tested on a clean clip.
- The fix: measure the shoulder relative to the hip. The clean clip then gave real angles (54.5, 64.8, 53.4 and 63.5 degrees) while both plate videos were still refused (23% to 57% shoulder movement), so the rule now separates real signal from noise.
- I deliberately did not loosen the limit to make a plate video pass, because that would be tuning to the answer.

## Other mistakes caught

1. **Wrong library version.** The first script used an interface the installed MediaPipe no longer had. The assistant's suggested version pin could not be installed either. Fixed by rewriting for the newer interface.
2. **A confidence number that measured the wrong thing.** One bar tracker reported 89% tracked while the drawn path was nonsense, because it counted any circle found as tracking. I found it by watching the video.
3. **A bar-line idea that was conceptually wrong.** The assistant proposed tracking the long horizontal bar line. From the side the bar is seen end-on, so the detector picked up wall and floor lines. I found this by drawing what the detector actually found.
4. **A depth fail that the video disagreed with.** The app read the hip 53 to 62 px above the knee and was about to call a fail. By eye the hip was near knee level; the plate was dragging the landmark. I stopped the change, reverted it, and the app now says the reading is the least reliable kind and cannot be confirmed.
5. **Overclaiming wording.** When two cases were merged, a hip far above the knee was described as "almost at standard". I caught it from a plate-video run and the wording was split into three cases.
6. **Over-engineering.** I pushed back on a bar-versus-hip travel ratio check that rejected paths that looked fine on the video. It was dropped for a simple trajectory rule.
7. **A rep missed by one pixel.** Rep detection dropped a real rep. A diagnostic script showed it missed the cutoff by 1 px, and the setting was adjusted and checked on all three videos.
8. **An assistant statement without evidence.** I was told the plate was followed through a rep before the run had been seen. I asked for the basis, and the assistant admitted there was none.
9. **A fix of the assistant's that broke a working video.** A mirrored plate video gave 1 rep instead of 3. The first change to rep detection fixed that, but when I re-ran all four videos the original plate video went from 3 reps to 4, because one noisy rep was counted twice. I found it only because I re-ran every video, not just the one being fixed. A rule that merges two bottoms less than a second apart, or without a real rise between them, fixed it, and I re-ran all four again.
10. **A fix that only partly worked.** The assistant changed the plate search to work out which way the lifter faces. On the mirrored plate video it helped one rep a little and left rep 1 unassessable. I did not accept it as solved: the limit is written in the build note, and the app says cannot assess when it loses the plate.

## How I verified results

- Compared rep counts with my own count of the video.
- Watched the skeleton and bar-path overlay frame by frame.
- Checked the shoulder and hip dots against screenshots.
- Ran the same module on three videos before accepting a rule.
- Kept thresholds labelled as the app's own choice wherever the reference gives no number.

## Prompts and traces

The full working record is the project journal (28 dated entries, with the mistakes marked). I can share selected parts on request.
