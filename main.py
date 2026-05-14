import csv
import math
import random
import statistics

# Gaussian Probability Function
def cal_probability(x, mean, stdev):
    exponent = math.exp(-(math.pow(x - mean, 2) / (2 * math.pow(stdev, 2))))
    return (1 / (math.sqrt(2 * math.pi) * stdev)) * exponent


# Load Dataset
dataset = []

with open('lab5.csv') as csvfile:
    lines = csv.reader(csvfile)
    for row in lines:
        if not row:
            continue
        try:
            dataset.append([float(attr) for attr in row])
        except ValueError:
            # Skip header or any malformed non-numeric row.
            continue

dataset_size = len(dataset)
print("Size of dataset is:", dataset_size)

accuracy_list = []   # Store accuracy values

# Run model 100 times
for run in range(100):

    train_size = int(0.7 * dataset_size)

    X_train = []
    X_test = dataset.copy()

    training_indexes = random.sample(range(dataset_size), train_size)

    for i in training_indexes:
        X_train.append(dataset[i])
        X_test.remove(dataset[i])

    # Separate data by class
    classes = {}

    for samples in X_train:
        last = int(samples[-1])
        if last not in classes:
            classes[last] = []
        classes[last].append(samples)

    summaries = {}

    # Calculate Mean & Std Dev
    for classValue, training_data in classes.items():
        summary = [
            (statistics.mean(attribute), statistics.stdev(attribute))
            for attribute in zip(*training_data)
        ]

        del summary[-1]  # Remove class column
        summaries[classValue] = summary

    X_prediction = []

    # Prediction
    for i in X_test:

        probabilities = {}

        for classValue, classSummary in summaries.items():

            probabilities[classValue] = 1

            for index, attr in enumerate(classSummary):

                probabilities[classValue] *= cal_probability(
                    i[index],
                    attr[0],
                    attr[1]
                )

        best_label, best_prob = None, -1

        for classValue, probability in probabilities.items():

            if best_label is None or probability > best_prob:

                best_prob = probability
                best_label = classValue

        X_prediction.append(best_label)

    # Accuracy Calculation
    correct = 0

    for index in range(len(X_test)):

        if X_test[index][-1] == X_prediction[index]:
            correct += 1

    accuracy = correct / float(len(X_test)) * 100

    print(f"Run {run+1} Accuracy:", accuracy)

    accuracy_list.append(accuracy)


# Save Accuracy to CSV file
with open('accuracy_results.csv', 'w', newline='') as file:

    writer = csv.writer(file)

    writer.writerow(["Run_Number", "Accuracy"])

    for i, acc in enumerate(accuracy_list):
        writer.writerow([i + 1, acc])

print("✅ Accuracy values saved to accuracy_results.csv")
