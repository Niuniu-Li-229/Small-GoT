# Narration script (en)

Record one clip per scene and save it as the file name shown (any of .m4a / .wav / .aiff / .mp3),
all in one folder, e.g. `visualization/video/voice_en/`. Leave about half a second of silence
at the start and the end of each clip. The screen for each scene is the deep link shown.

## scene00  ·  title card

This is a quick tour of the Small-GoT visualization. Every number on the page comes from one real V2V4Real test sample and our trained S3 model.

## scene01  ·  tab=raw

Tab zero is the raw input. The model never sees the point cloud, only each car's detected boxes at two frames. Blue boxes come from the asker, orange ones from the other car.

## scene02  ·  tab=raw&card=4

Every position is moved into the asker's frame at time t: shift, then rotate. So the asker's previous pose, at minus 1.78 meters, means it drove 1.78 meters in 0.1 seconds.

## scene03  ·  tab=token&card=1

Tab one turns everything into a token of 128 numbers: a small MLP, plus learned tags for frame and type. This sample has 24 tokens.

## scene04  ·  tab=token&card=3

Here the MLP is opened up. Each neuron takes a weighted sum, passes a GELU switch, and writes its pattern into the output. Click any neuron to see the real numbers.

## scene05  ·  tab=token&card=4

Headings are given as sine and cosine, because 179 and minus 179 degrees are only 2 degrees apart, but as raw angles they differ by more than 6.

## scene06  ·  tab=tf&card=1&step=3

Tab two is the three-layer Transformer, step by step, with real matrices. Each token gets a query, a key and a value: a question, a label, and the content it hands over.

## scene07  ·  tab=tf&card=1&step=4

Queries times keys give match scores. Softmax turns each row into weights that add up to one, and the values are mixed by those weights.

## scene08  ·  tab=tf&card=2

You can also follow one token: whom it asks, and what it collects.

## scene09  ·  tab=tf&card=3

Different heads attend to different things. Here, one head in layer 2 puts 81 percent of the asker's attention on the other car.

## scene10  ·  tab=heads&card=1&node=q2

In tab three, the nine heads answer one question at a time, following the graph of thoughts. In this sample, the model's only mistake from Q1 to Q8 is missing 4 occluders.

## scene11  ·  tab=heads&card=1&node=q9

Q9 then reads the scene summary and Q8's speed and steering, and plans 6 waypoints over 3 seconds. The official L2 error here is 1.27 meters.

## scene12  ·  tab=loss

Tab four is the loss: cross-entropy for boxes and classes, and L2 distance for positions. The nine losses are simply added up.

## scene13  ·  tab=train

Tab five is training. The validation loss levels off after about 20 epochs, and we keep the model from epoch 38, chosen by the validation Q9 error.

## scene14  ·  tab=test

Tab six covers all 3,446 test samples. S3's mean L2 is 1.72 meters, with 93 percent speed and 98.5 percent steering accuracy. The page switches between English and Chinese, so feel free to explore it yourself.
