# Future work

Changes I plan or propose.

## Method

- **A harder out-of-scope test.** [Zhang and others (2022)](https://aclanthology.org/2022.nlp4convai-1.2/) found few of CLINC150's out-of-scope requests related to the two domains they checked, though Larson and others call them often similar in topic to in-scope requests. Holding some intents out of training and treating their requests as out of scope, as Zhang and others and [Zhou and others (2023)](https://aclanthology.org/2023.acl-long.595/) do, would test requests that sit close to supported ones, which Zhang and others found much harder (Table 4).
- **A guaranteed false-alarm rate.** The limit beyond which a request is declined is set to accept 95% of the fitting half's in-scope requests, with no promise attached. Certifying it on the held-out half, together with the exit threshold, would need a joint test over both settings, such as the graphical tests in Learn then Test ([Angelopoulos and others, 2021](https://arxiv.org/abs/2110.01052), section 2.3).
- **Less overhead per layer.** Compiling the model with `torch.compile`, or checking an exit only every few layers, could cut the time that checking exits costs at one request at a time. Both would need the timing and the agreement with the evaluation checked again.
- **A separately pretrained small network.** DistilBERT ([Sanh and others, 2019](https://arxiv.org/abs/1910.01108)), a 6-layer copy of BERT trained to imitate it, would be a stronger fixed-size comparison than BERT's first 6 layers alone, at the cost of a second pretrained network.
