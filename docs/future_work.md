# Future work

Changes I plan or propose.

## Method

- **A harder out-of-scope test.** [Zhang and others (2022)](https://aclanthology.org/2022.nlp4convai-1.2/) found few of CLINC150's out-of-scope requests related to the two domains they checked, though Larson and others call them often similar in topic to in-scope requests. Holding some intents out of training and treating their requests as out of scope, as Zhang and others and [Zhou and others (2023)](https://aclanthology.org/2023.acl-long.595/) do, would test requests that sit close to supported ones, which Zhang and others found much harder (Table 4).
- **A separately pretrained small network.** DistilBERT ([Sanh and others, 2019](https://arxiv.org/abs/1910.01108)), a 6-layer copy of BERT trained to imitate it, would be a stronger fixed-size comparison than BERT's first 6 layers alone, at the cost of a second pretrained network.
