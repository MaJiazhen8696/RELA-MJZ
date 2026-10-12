def compute_text_category_metrics(predictions, superclass_names):
    samples = [sample for sample in predictions if not sample['gt_nt']]
    result = {'text_category_samples': len(samples)}
    if not samples:
        return result

    num_classes = len(superclass_names)
    support = [0] * num_classes
    true_positive = [0] * num_classes
    predicted_count = [0] * num_classes
    top1_hits = 0
    exact_matches = 0

    for sample in samples:
        probabilities = sample['text_category_probs']
        labels = set(sample['gt_superclasses'])
        assert len(probabilities) == num_classes
        assert labels and all(0 <= label < num_classes for label in labels)
        predicted = {index for index, probability in enumerate(probabilities) if probability >= 0.5}
        top1 = max(range(num_classes), key=probabilities.__getitem__)
        top1_hits += top1 in labels
        exact_matches += predicted == labels
        for index in labels:
            support[index] += 1
        for index in predicted:
            predicted_count[index] += 1
        for index in labels & predicted:
            true_positive[index] += 1

    result['text_category_top1_hit'] = 100. * top1_hits / len(samples)
    result['text_category_exact_match'] = 100. * exact_matches / len(samples)
    result['text_category_micro_recall'] = 100. * sum(true_positive) / sum(support)
    result['text_category_micro_f1'] = 200. * sum(true_positive) / (sum(support) + sum(predicted_count))
    recalls = [true_positive[index] / support[index] for index in range(num_classes) if support[index] > 0]
    result['text_category_macro_recall'] = 100. * sum(recalls) / len(recalls)
    for index, name in enumerate(superclass_names):
        result['text_category_support_' + name] = support[index]
        if support[index] > 0:
            result['text_category_recall_' + name] = 100. * true_positive[index] / support[index]
    return result
