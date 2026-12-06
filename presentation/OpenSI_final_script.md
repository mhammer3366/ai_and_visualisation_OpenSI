## 1 · Title (0:15)
Hi, we are team OpenSI. Our question: can AI play GeoGuessr? On the right are real test photos with the true country and the model's guess. The top row is right. The bottom row is wrong, but always a neighbour. Today: where the model fails, and why.

## 2 · Setup (0:35)
Our model is StreetCLIP, a vision transformer from the CLIP family, fine-tuned on street photos. It has two halves. The image encoder turns the photo into a vector. The text encoder turns one sentence per country into a vector, like "A Street View photo in Japan". The closest sentence wins, here Japan with 91 percent. Our data is the OpenStreetView-5M test set, about 210,000 photos. The model gets 49 percent right. The two pairs used slightly different prompts, so numbers differ a bit.

## 3 · Questions (0:30)
We asked four questions. Where do the wrong guesses go? When is the model confidently wrong? Which parts of the photo does it use? And does the environment matter? Each pair wrote its own code and plots. In Phase I, pair A worked with AI and pair B without. In Phase II we swapped. Pair A looked at where photos sit in the embedding space, pair B at how photos match the prompts.

## 4 · Phase I, Q1 (0:35)
We expected look-alike neighbours to get confused, like Austria and Bavaria. That was right. On the left, pair B's confusion matrix: the mistakes form blocks inside regions. On the right, pair A counted the borders between the true and the guessed country. Mistakes are 13 times more often a direct neighbour than random pairs. But some countries far away attract many guesses, like Angola. We come back to that.

## 5 · Phase I, Q2 (0:35)
We expected the model to be unsure on such varied photos. Overall, its confidence is honest. But its worst errors are 99 percent sure: US roads guessed as the country Georgia. 96 percent of all Georgia guesses were US photos. The model reads the US state. Adding the subregion fixed this, but real Georgia is still almost never recognised. Pair B also found rotated photos as a second cause.

## 6 · Phase I, Q3 (0:35)
We expected roads, vegetation and buildings to matter most. To test this, we hid one part of the photo with a gray mask and compared it with random masks of the same size. Both pairs found the same order: hiding vegetation hurts most, then buildings. The sky is no clue. Lane markings matter more than the road surface.

## 7 · Phase I, Q4 (0:30)
We expected climate to matter, and cities to be easier. On the left, accuracy goes from 35 percent in tropical climates to 70 percent in cold ones. But pair A computed what the country mix alone predicts, and the bars match. So climate is mostly the countries. Only built-up areas stay better inside the same country, by 7 points.

## 8 · Phase II bridge (0:30)
In Phase II we open both halves of the model. Phase I left these questions open. We took out the image embeddings, the text embeddings of the prompts, and Grad-CAM heat maps, split by photo segments. "Extra heat" means more heat than the size of the segment. Both pairs used Grad-CAM. Pair A also used kNN and PCA on the embeddings, pair B the text embeddings and classifiers without text.

## 9 · Phase II, Q1 (0:40)
We expected a mix of look-alike photos and prompt effects. On the left, pair A: countries that are close in the embedding space are confused much more often, about 160 times for the closest pairs. On the right, pair B used the same photos without any text. Orange is with prompts, green without. Angola loses 90 percent of its wrong guesses. So most attractors come from the prompts. Canada is the exception: US photos really do look Canadian.

## 10 · Phase II, Q2 Georgia (0:40)
From Phase I we expected the Georgia error on the text side, and now we see why. On the left: real Georgia photos look like Azerbaijan, Bulgaria and Romania, which is plausible. On the right: the word "Georgia" is closest to North Carolina, South Carolina and Alabama. The map shows every US photo; the red spot sits on the state of Georgia. Pair A's kNN finds real Georgia in 29 percent of photos; the prompt finds none.

## 11 · Phase II, confident errors (0:35)
Pair A expected confident errors to be unusual photos. They are not. In the PCA, the black confident US-to-Canada errors sit inside the Canada cloud. kNN agrees: for 45 percent of confident errors, the neighbours vote for the guessed country. On the right, pair B's Grad-CAM: in confident errors, the model looks less at the road and more at vegetation. For US-to-Georgia it is 47 percent forest. And fine-tuning does not explain the training list: the original CLIP has the same gap.

## 12 · Phase II, Q3 (0:50)
We expected Grad-CAM to agree with the Phase I masking. On the left, pair A: each dot is one part of the photo. Across: how much more heat it gets than its size suggests. Up: how much hiding it hurt in Phase I. They agree strongly, 0.93. With raw heat only 0.36, because the big sky gets heat just for its size, but hiding it does not hurt. On the right, pair B, single photos: the model barely looks at the Canadian field, but without it the guess flips. It looks at the Somali trees, but does not need them. Grad-CAM shows attention, masking shows need.

## 13 · Phase II, Q4 (0:40)
We expected cities to be easier because the photos carry more information. Easier, yes. More information, no. Pair A: the prompts gain almost 10 points in cities, but the photos are not more typical, and the heat maps just follow the area. So pair A suspected the prompts. Pair B confirmed it: without text there is no city bonus, only the prompts gain. And near a border, every method is at chance, just like climate and land cover alone: the model learned regions, not borders.

## 14 · Conclusion (0:30)
The errors we saw in Phase I have causes inside the model: neighbours from the image space, Georgia and the attractors from the prompts. What surprised us most: read without text, the same embeddings are more accurate than with the prompts. So, can AI play GeoGuessr? Like a good regional player: it knows the region, but country names are its weak link.

## 15 · AI4Vis, roles swapped (0:45)
What changed with AI? In both phases, about one in three AI suggestions had to be fixed or rejected: 14 of 37 in Phase I, 8 of 23 in Phase II. With AI we tried more and kept less: about ten plot designs in an hour, seven kept. AI suggested the text side and random baselines. Humans found the rotated photos and the 50-kilometre rule. Both phases reached the same main results. Pair A without AI: slower, plots were a pain, but every step understood.

## 16 · How we worked with AI (0:55)
Planning was mixed: the first plan only confirmed Phase I, until we asked "is this the right direction?". Coding and debugging helped most: a 10-hour Grad-CAM run took 15 minutes after the fix. Exploring plot designs was also fast. Reading results was the least reliable. AI labelled US forest roads as "cypress trees", and one plot claimed an effect that vanished inside countries. These mistakes looked correct, so humans mattered for the direction, the controls, and checking photos and numbers. From Phase I to II, we learned to tell the AI our setup first, let it explore, and keep only clear results. Thank you!
