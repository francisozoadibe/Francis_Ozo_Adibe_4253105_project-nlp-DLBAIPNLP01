from classifier import DocumentClassifier

# Initialize and load model
classifier = DocumentClassifier()
classifier.load_model(
    model_path='models/best_model.pkl',
    vectorizer_path='models/vectorizer.pkl',
    target_names_path='models/target_names.pkl'
)

# Classify a single document
text = "This is a technology article about artificial intelligence"
category = classifier.predict(text)
print(f"Category: {category}")

# Get prediction with confidence
category, confidence = classifier.predict_with_confidence(text)
print(f"Category: {category}, Confidence: {confidence:.2%}")

# Classify multiple documents
texts = [
    "Sports news: Team wins championship",
    "Political analysis: New policies announced"
]
categories = classifier.predict_batch(texts)
for text, category in zip(texts, categories):
    print(f"{text[:50]}... -> {category}")