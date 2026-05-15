"""
Email Spam Detection System
Train & Save Model Script
Uses Multinomial Naive Bayes - extremely lightweight, minimal resources.
"""

import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ---------------------------------------------------------------------------
# Built-in Dataset  (no file download needed)
# You can extend this list with your own emails.
# ---------------------------------------------------------------------------
SPAM_EMAILS = [
    "Congratulations! You have won a $1,000,000 prize. Click here to claim now!",
    "FREE OFFER! Get a free iPhone 15 by clicking this link immediately",
    "URGENT: Your account has been suspended. Verify your identity now to avoid closure",
    "You are selected for a special lottery. Send your bank details to claim your reward",
    "Earn $500 a day working from home! No experience needed. Limited time offer!",
    "Buy cheap Viagra online! No prescription needed. Best prices guaranteed.",
    "Hot singles in your area want to meet you tonight! Click here NOW",
    "You have been pre-approved for a $50,000 loan. No credit check required!",
    "WINNER WINNER! You have been chosen. Reply with your SSN to claim prize.",
    "Make money fast! Invest $100 and earn $10000 in 24 hours. 100% guaranteed.",
    "Cheap medications online! Lowest prices! No prescription! Order today!",
    "FREE casino credits worth $500. Sign up now and triple your money overnight!",
    "Your PayPal account is limited. Please click here to restore access immediately.",
    "Congratulations, you won a vacation package! Act now before it expires.",
    "Investment opportunity! Double your savings guaranteed. Risk-free returns!",
    "Click here to unsubscribe and receive free gifts worth $200!",
    "ALERT: Suspicious login detected on your bank account. Click to verify now!",
    "Nigerian prince needs your help to transfer $10 million. You get 30% share.",
    "Watch free movies online! No subscription needed. Click the link below.",
    "You have pending messages from secret admirers. Click here to read them!",
    "Claim your complimentary gift card. Limited offer expires in 24 hours!",
    "Lose 20 pounds in 2 weeks! Miracle pill approved by doctors. Order now!",
    "Dear winner, You have won $5000 in the weekly draw. Provide bank details.",
    "Work from home and earn $2000 per week! No skills needed. Start today!",
    "Special discount 90% OFF all products! Buy now, offer ends at midnight!",
    "Your computer is infected! Download our antivirus software immediately.",
    "Get a free trial of premium software. No credit card required. Download now!",
    "Meet lonely housewives online! Chat for free. Click the link below.",
    "You qualify for government cash assistance. Apply now to receive $4500.",
    "Best weight loss secret revealed! Burn fat fast with our proven formula.",
]

HAM_EMAILS = [
    "Hi John, please review the attached quarterly report before our 3pm meeting.",
    "Your order #12345 has been shipped and will arrive by Friday. Track it here.",
    "Meeting reminder: Project standup at 10am tomorrow in Conference Room B.",
    "Please find attached the invoice for last month's services. Payment due in 30 days.",
    "Happy Birthday! Hope you have a wonderful day with family and friends.",
    "Can you send me the updated budget spreadsheet when you get a chance?",
    "Your flight booking confirmation: AA1234, departing June 15 at 9:00 AM.",
    "Team lunch is scheduled for Thursday at noon. Restaurant is TBD. RSVP please.",
    "The PR you submitted has been reviewed and approved. Good work on the refactor!",
    "Hi, I wanted to follow up on our conversation from last week about the project.",
    "Please submit your timesheet by end of day Friday for payroll processing.",
    "New comment on your GitHub issue #456: The bug has been reproduced and assigned.",
    "Your subscription to Netflix has been renewed for another month. Amount: $15.99",
    "Reminder: Your dentist appointment is tomorrow at 2:30 PM. Please confirm.",
    "The weekly report is ready. Sales increased by 8% compared to last quarter.",
    "I've updated the shared document with the new design mockups. Please review.",
    "Coffee chat this week? I'd love to catch up and hear about your new role.",
    "Your GitHub Actions workflow completed successfully. All tests passed.",
    "The board meeting minutes have been circulated. Please acknowledge receipt.",
    "Hi team, we are moving the standup to 9:30am starting next Monday. Noted?",
    "Please review the contract terms and let me know if you have any questions.",
    "Your package has been delivered. It was left at the front door at 2:45 PM.",
    "Invitation: Team building event on June 20th. Please RSVP by June 15th.",
    "The database migration was successful. All services are back online.",
    "Your annual performance review is scheduled for next Tuesday at 11 AM.",
    "Thanks for attending the webinar. Here is the recording link for your reference.",
    "Your insurance renewal is due next month. Review your coverage options here.",
    "Sprint retrospective notes from today's session are attached for your review.",
    "Hi, I found a great article on Python best practices you might find useful.",
    "Friendly reminder to complete the mandatory compliance training by month end.",
]

def train_and_save():
    """Train the Naive Bayes classifier and save it to disk."""
    print("=" * 55)
    print("  Email Spam Detection System - Model Trainer")
    print("=" * 55)

    # Build dataset
    texts  = SPAM_EMAILS + HAM_EMAILS
    labels = ["spam"] * len(SPAM_EMAILS) + ["ham"] * len(HAM_EMAILS)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Pipeline: TF-IDF + Naive Bayes (very light-weight)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2),
        )),
        ("clf", MultinomialNB(alpha=0.1)),
    ])

    print(f"\n[*] Training on {len(X_train)} samples...")
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[+] Accuracy on test set: {acc * 100:.1f}%")
    print("\n[+] Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"[+] Model saved to: {model_path}")
    return pipeline


if __name__ == "__main__":
    train_and_save()
