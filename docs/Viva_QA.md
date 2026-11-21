# Viva practice: likely questions and short answers

There are 27 questions. All numbers are from `results/all_models_subsetB_stats.txt` (Subset B: 427 held-out images, 3,941 labelled vehicles) and the paper. Each answer is short enough to say in about 30 seconds. Both team members should be able to give every answer.

## Motivation and dataset

### 1. Why did you do this project?
Cities in Pakistan need traffic counts to plan roads and signals. Popular vision models are trained on large datasets such as COCO, which has no class for auto-rickshaws, qingqis or donkey carts. We wanted to know if general-purpose AI can count our traffic, or if a small amount of local data does better.

### 2. What is PK-Traffic-1280?
It is our dataset of 1,280 street images with 35,879 vehicles labelled by hand in 8 classes: car, motorcycle, auto-rickshaw, bus, truck, qingqi, donkey cart and bicycle. It has three subsets: A (428 web images), B (427 video frames from Karachi, Lahore and Rawalpindi, 100 of them at night) and C (425 dense 4K frames).

### 3. Isn't 1,280 images too small?
The dataset is dense: 35,879 hand-drawn boxes, about 28 vehicles per image, from three cities, day and night, with three local classes that big datasets lack. Our result is that 833 labelled images were already enough for two open models to beat GPT-4o and Claude on counting error. That is the point: a small local dataset goes a long way.

### 4. Why are the Subset A images low resolution?
They are real web images of city streets (median 300 x 192 pixels), and real traffic images are often small or blurry. They also gave a useful finding: without fine-tuning, GPT-4o and Claude found only about 1 in 10 vehicles in them.

### 5. How do you know the test set was never used in training?
Training used 833 images from Subsets A and C (694 train, 139 validation). Subset B was kept aside from the start and only used for the final test. Be ready to explain where the Subset B frames came from and why they cannot overlap with A and C.

### 6. How common are the classes COCO lacks?
In the test set, auto-rickshaws, qingqis and donkey carts are 367 of 3,941 vehicles (9.3%): 332 rickshaws, 26 qingqis and 9 donkey carts.

### 7. How did you make sure the labels are consistent?
Be honest here. Describe how you labelled (the annotation guide in `dataset/annotation_guide.pdf`, Roboflow, who checked whose work). If you did not measure agreement between labellers, say so and call it a limitation.

## Method

### 8. Which models did you compare?
Two general-purpose models used zero-shot through their APIs: GPT-4o and Claude. Two open models we fine-tuned on the 833 images: Qwen2-VL-7B-Instruct (a vision-language model, 4-bit QLoRA, LoRA rank 32, 2 epochs, one T4 GPU) and YOLO26m (an object detector).

### 9. Isn't it unfair to compare fine-tuned models with zero-shot ones?
That comparison is the research question. General-purpose models are what many people would use first, because they need no training. We asked if 833 local images are enough to beat them. They were, on counting error. Inside the test itself everything was the same for all four models: the same 427 images, the same prompt for the language models, the same answer parser and the same scoring.

### 10. Why did you score counts and not bounding boxes?
GPT-4o and Claude cannot give reliable boxes, so counting was the only measure all four models could be scored on fairly. For each image and class we compare the predicted count with the true count: TP = min(predicted, true), FP = extra predictions, FN = missed vehicles.

### 11. What is MAE here?
Mean absolute error: for every image and every class, the difference between the predicted count and the true count, averaged. Lower is better.

### 12. Why Qwen2-VL and YOLO26?
Qwen2-VL is an open vision-language model, so it answers the same prompt as GPT-4o and Claude. YOLO26 is a fast detector that can run on video. Having both shows that local data helps two very different kinds of model.

### 13. How did you pick YOLO26's confidence threshold?
On the validation set only (0.25). It was never tuned on the test set.

## Results and statistics

### 14. What is your main result?
Both fine-tuned models made fewer counting mistakes than both general models. MAE: YOLO26 0.452, Qwen2-VL 0.463, Claude 0.509, GPT-4o 0.519. YOLO26's error is 13% lower than GPT-4o's, and Qwen2-VL's is 11% lower.

### 15. Are these differences significant?
Yes, with paired Wilcoxon tests on the per-image errors. Qwen2-VL vs GPT-4o p = 0.0007, vs Claude p = 0.0039. YOLO26 vs GPT-4o p = 0.0010, vs Claude p = 0.0066. All four are below the Bonferroni level 0.0083 (0.05 divided by 6 tests). The 95% bootstrap confidence intervals of the MAE differences do not include zero.

### 16. Which is better, YOLO26 or Qwen2-VL?
On counting error they are tied (p = 0.90). Qwen2-VL finds more vehicles (recall 88% vs 77%) and scores higher on the 8-class average (macro F1 0.494 vs 0.448). YOLO26 has fewer false alarms (precision 82% vs 76%) and is fast enough to run on video.

### 17. GPT-4o has the highest precision. Doesn't that mean it is the best?
GPT-4o's precision is 92.6%, so when it names a vehicle it is usually right. But it finds only 60% of the vehicles and undercounts by about 3.3 vehicles per image. For counting traffic, missing vehicles is the bigger problem.

### 18. What does the bias number mean?
Average predicted total minus true total per image. GPT-4o −3.27, Claude −3.09, YOLO26 −0.59, Qwen2-VL +1.46. The general models undercount; Qwen2-VL slightly overcounts.

### 19a. Some GPT-4o answers failed. What did you do about them?
On the first run, 28 of the 427 Subset B photos got no zero-shot answer from GPT-4o (API error 429, the account was out of credits). They were counted as 0 vehicles, which made GPT-4o look slightly worse. We did not invent numbers. We sent those same 28 photos again with the same prompt, settings and parser (the API answered with the snapshot gpt-4o-2024-08-06; the snapshot of the first run was not recorded). We report both versions: first run MAE 0.540, with the re-run 0.519. The conclusions do not change: every fine-tuned vs zero-shot MAE comparison is still below the Bonferroni level 0.0083. Two things did change and the paper says so: the Subset B gap between Claude and GPT-4o is no longer significant (p = 0.38), and GPT-4o's macro F1 (0.496) is now about equal to Qwen v3 (0.494), so we do not claim a macro F1 winner. All files are in results/gpt4o_rerun/.

### 19. Your test images come from videos. Doesn't that inflate your confidence?
Frames from the same video look alike, so the bootstrap intervals may be a little narrower than the true uncertainty. The main differences are large compared with the intervals, but you can say a video-level bootstrap is a good next check.

### 20. Did you train more than once?
Each model was trained once, on a single T4 GPU. All comparisons are paired on the same 427 images, and repeat runs with different seeds are part of our future work.

## Limits

### 21. Why are qingqis so hard for every model?
Out of 26 qingqis in the test set, GPT-4o found 8, YOLO26 3, Claude 1 and Qwen2-VL 0. Most of our qingqi training examples (137 of 145 images) came from 7 congested Subset C sequences, which look different from the street-level test videos, and models often split a qingqi into a motorcycle box and a rickshaw box. That is why YOLO26 v2 will be trained on more qingqi and donkey cart footage.

### 22. Does local data always help, then?
For common classes and for overall counting error, yes. For rare classes with very few training examples it was not enough. Our class-balanced sampling did not fix the qingqi problem.

### 23. Which Claude and GPT-4o versions did you test, and when?
Check the benchmark scripts and their logs before the viva and give the exact model names and dates. API models change over time, so the results describe those versions.

## Live app and next steps

### 24. What does your app do?
It runs YOLO26 on images or video, tracks each vehicle with ByteTrack so it is counted only once, and shows a traffic heat map and a count timeline. It runs on a normal laptop CPU.

### 25. Are the demo videos part of your results?
No. They are public street videos used only to show the app working. The scores come only from the 427 test images.

### 26. What would you do with more time?
Collect more qingqi and donkey cart footage and train YOLO26 v2, repeat training runs, test more open vision-language models, and build a roadside system where YOLO26 counts and a vision-language model explains what it sees.

### 27. What did you personally contribute?
Each of you should prepare your own answer: who collected and labelled data, who wrote the benchmark and statistics, who fine-tuned the models, and who built the app.
