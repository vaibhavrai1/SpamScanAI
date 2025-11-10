import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.graph_objects as go
import plotly.express as px

# Set page config
st.set_page_config(page_title="Spam Email Classifier", page_icon="📧", layout="wide")

# Title and description
st.title("📧 Spam Email Classifier")
st.markdown("""
Welcome to the **Spam Email Classifier**! This app uses Machine Learning to identify spam emails.
Learn how Natural Language Processing (NLP) and classification algorithms work together.
""")

# Sample dataset - Common spam and ham emails
@st.cache_data
def load_sample_data():
    emails = [
        # Spam emails
        ("WINNER!! You have won $1,000,000! Click here to claim your prize now!", "spam"),
        ("Congratulations! You've been selected for a FREE iPhone. Act now!", "spam"),
        ("URGENT: Your account will be closed. Verify your information immediately.", "spam"),
        ("Make money fast! Work from home and earn $5000 per week!", "spam"),
        ("Buy cheap medications online. No prescription needed!", "spam"),
        ("You have inherited $5 million from a distant relative. Contact us!", "spam"),
        ("Hot singles in your area want to meet you! Click here!", "spam"),
        ("Lose 20 pounds in 2 weeks with this miracle pill!", "spam"),
        ("CONGRATULATIONS! You are our lucky winner. Claim your reward!", "spam"),
        ("Get a loan approved in 5 minutes. Bad credit OK!", "spam"),
        ("FREE GIFT CARD! Click now to receive your $100 Walmart card!", "spam"),
        ("Your computer is infected! Download this software now!", "spam"),
        ("Make thousands weekly from home. No experience required!", "spam"),
        ("SPECIAL OFFER: Luxury watches at 90% off. Limited time!", "spam"),
        ("You've won a free vacation to the Bahamas! Claim now!", "spam"),
        ("Enlarge your income with our proven system!", "spam"),
        ("ALERT: Suspicious activity on your account. Verify now!", "spam"),
        ("Get rich quick with this investment opportunity!", "spam"),
        ("FREE trial - Premium subscription. Cancel anytime!", "spam"),
        ("Your tax refund is ready. Click to claim $2,500!", "spam"),
        
        # Ham (legitimate) emails
        ("Hi John, can we reschedule our meeting to 3pm tomorrow?", "ham"),
        ("Your order #12345 has been shipped. Track your package here.", "ham"),
        ("Reminder: Team lunch today at noon in the cafeteria.", "ham"),
        ("Thanks for your email. I'll review the documents and get back to you.", "ham"),
        ("Your electricity bill for March is ready. Amount due: $85.50", "ham"),
        ("Meeting notes from yesterday are attached. Please review.", "ham"),
        ("Happy birthday! Hope you have a wonderful day!", "ham"),
        ("Your appointment with Dr. Smith is confirmed for May 15th at 2pm.", "ham"),
        ("Project deadline extended to Friday. Let me know if you have questions.", "ham"),
        ("Thank you for your purchase. Your receipt is attached.", "ham"),
        ("The quarterly report is due next Monday. Please submit on time.", "ham"),
        ("Your subscription renewal is coming up on June 1st.", "ham"),
        ("Great job on the presentation today! The client was impressed.", "ham"),
        ("Can you send me the latest version of the budget spreadsheet?", "ham"),
        ("Your flight to Boston is confirmed. Departure: 8am on Tuesday.", "ham"),
        ("Reminder: Please complete the annual survey by end of week.", "ham"),
        ("The conference room is booked for your meeting at 10am.", "ham"),
        ("Your package was delivered today at 2:35pm.", "ham"),
        ("Welcome to our newsletter! Here's this week's update.", "ham"),
        ("Your payment of $125.00 has been received. Thank you!", "ham"),
        ("Let me know when you're available for a quick call.", "ham"),
        ("The system maintenance is scheduled for Saturday night.", "ham"),
        ("Your library books are due next week. Please return or renew.", "ham"),
        ("Congratulations on your promotion! Well deserved.", "ham"),
        ("Your insurance policy renewal documents are attached.", "ham"),
    ]
    
    df = pd.DataFrame(emails, columns=['email', 'label'])
    return df

# Text preprocessing function
def preprocess_text(text):
    """Clean and preprocess email text"""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

# Train the model
@st.cache_resource
def train_model():
    df = load_sample_data()
    
    # Preprocess all emails
    df['cleaned_email'] = df['email'].apply(preprocess_text)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_email'], 
        df['label'], 
        test_size=0.2, 
        random_state=42
    )
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Train Naive Bayes classifier
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    
    # Calculate accuracy
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    
    return model, vectorizer, accuracy, cm, report, X_test, y_test, y_pred

# Load model and data
model, vectorizer, accuracy, cm, report, X_test, y_test, y_pred = train_model()

# Sidebar - Information
with st.sidebar:
    st.header("📚 How It Works")
    st.markdown("""
    **Step 1: Text Preprocessing**
    - Convert to lowercase
    - Remove special characters
    - Remove extra spaces
    
    **Step 2: Vectorization**
    - TF-IDF converts text to numbers
    - Measures word importance
    
    **Step 3: Classification**
    - Naive Bayes algorithm
    - Predicts spam or ham
    - Returns confidence score
    """)
    
    st.markdown("---")
    st.metric("Model Accuracy", f"{accuracy*100:.1f}%")
    st.markdown(f"""
    - **Spam Precision**: {report['spam']['precision']*100:.1f}%
    - **Ham Precision**: {report['ham']['precision']*100:.1f}%
    """)

# Main content - Tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Test Classifier", "📊 Model Performance", "📝 Sample Emails", "🧠 Learn More"])

with tab1:
    st.header("Test the Spam Classifier")
    st.markdown("Enter any email text below to check if it's spam or not:")
    
    # Text input
    user_input = st.text_area(
        "Email Text:",
        height=150,
        placeholder="Type or paste an email message here..."
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        classify_button = st.button("🔍 Classify Email", type="primary", use_container_width=True)
    
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.rerun()
    
    if classify_button and user_input:
        # Preprocess
        cleaned_input = preprocess_text(user_input)
        
        # Vectorize
        input_tfidf = vectorizer.transform([cleaned_input])
        
        # Predict
        prediction = model.predict(input_tfidf)[0]
        probability = model.predict_proba(input_tfidf)[0]
        
        # Get probabilities
        spam_prob = probability[1] * 100
        ham_prob = probability[0] * 100
        
        # Display result
        st.markdown("---")
        st.subheader("Classification Result:")
        
        if prediction == "spam":
            st.error(f"🚨 **This email is SPAM** (Confidence: {spam_prob:.1f}%)")
        else:
            st.success(f"✅ **This email is HAM (Not Spam)** (Confidence: {ham_prob:.1f}%)")
        
        # Probability bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=['Ham (Not Spam)', 'Spam'],
                y=[ham_prob, spam_prob],
                marker_color=['#28a745', '#dc3545'],
                text=[f'{ham_prob:.1f}%', f'{spam_prob:.1f}%'],
                textposition='auto',
            )
        ])
        fig.update_layout(
            title="Prediction Confidence",
            yaxis_title="Probability (%)",
            showlegend=False,
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Show preprocessing
        with st.expander("🔧 See Preprocessing Steps"):
            st.markdown(f"**Original Text:**\n```\n{user_input}\n```")
            st.markdown(f"**Cleaned Text:**\n```\n{cleaned_input}\n```")
    
    elif classify_button:
        st.warning("⚠️ Please enter some email text to classify.")

with tab2:
    st.header("Model Performance Metrics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Overall Accuracy", f"{accuracy*100:.1f}%")
        st.metric("Total Emails in Dataset", len(load_sample_data()))
    
    with col2:
        st.metric("Training Set", "80%")
        st.metric("Test Set", "20%")
    
    st.markdown("---")
    
    # Confusion Matrix
    st.subheader("📊 Confusion Matrix")
    st.markdown("Shows how many predictions were correct or incorrect:")
    
    fig_cm = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['Ham', 'Spam'],
        y=['Ham', 'Spam'],
        color_continuous_scale='Blues',
        text_auto=True
    )
    fig_cm.update_layout(height=400)
    st.plotly_chart(fig_cm, use_container_width=True)
    
    # Detailed metrics
    st.markdown("---")
    st.subheader("📈 Detailed Classification Metrics")
    
    metrics_df = pd.DataFrame({
        'Class': ['Ham (Not Spam)', 'Spam'],
        'Precision': [f"{report['ham']['precision']*100:.1f}%", f"{report['spam']['precision']*100:.1f}%"],
        'Recall': [f"{report['ham']['recall']*100:.1f}%", f"{report['spam']['recall']*100:.1f}%"],
        'F1-Score': [f"{report['ham']['f1-score']*100:.1f}%", f"{report['spam']['f1-score']*100:.1f}%"],
    })
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    
    with st.expander("ℹ️ What do these metrics mean?"):
        st.markdown("""
        - **Precision**: When the model predicts spam, how often is it correct?
        - **Recall**: Of all actual spam emails, how many did the model catch?
        - **F1-Score**: Balanced measure combining precision and recall
        - **Accuracy**: Overall, how many predictions were correct?
        """)

with tab3:
    st.header("Sample Emails from Training Data")
    st.markdown("Here are some examples of emails used to train the model:")
    
    df = load_sample_data()
    
    # Filter options
    filter_option = st.radio("Show:", ["All Emails", "Spam Only", "Ham Only"], horizontal=True)
    
    if filter_option == "Spam Only":
        df_display = df[df['label'] == 'spam']
    elif filter_option == "Ham Only":
        df_display = df[df['label'] == 'ham']
    else:
        df_display = df
    
    # Display as cards
    for idx, row in df_display.iterrows():
        if row['label'] == 'spam':
            st.error(f"**🚨 SPAM**\n\n{row['email']}")
        else:
            st.success(f"**✅ HAM (Not Spam)**\n\n{row['email']}")
        st.markdown("")

with tab4:
    st.header("🧠 Understanding the Machine Learning Pipeline")
    
    st.markdown("""
    ### What is Spam Classification?
    Spam classification is a text classification problem where we train a computer to automatically 
    identify unwanted emails (spam) from legitimate ones (ham).
    
    ### The Process:
    """)
    
    st.markdown("#### 1️⃣ Data Collection")
    st.info("We gathered sample emails labeled as 'spam' or 'ham' to train our model.")
    
    st.markdown("#### 2️⃣ Text Preprocessing")
    st.info("""
    Before feeding text to our model, we clean it:
    - Convert to lowercase
    - Remove punctuation and numbers
    - Remove extra spaces
    """)
    
    st.markdown("#### 3️⃣ Feature Extraction (TF-IDF)")
    st.info("""
    **TF-IDF** (Term Frequency-Inverse Document Frequency) converts text into numbers:
    - **TF**: How often a word appears in an email
    - **IDF**: How unique/rare a word is across all emails
    - Words like "winner" or "free" often have high TF-IDF scores in spam
    """)
    
    st.markdown("#### 4️⃣ Model Training (Naive Bayes)")
    st.info("""
    **Naive Bayes** is a probabilistic algorithm that:
    - Learns patterns from training data
    - Calculates probability of spam based on words
    - Makes predictions on new emails
    """)
    
    st.markdown("#### 5️⃣ Prediction")
    st.info("""
    When you enter a new email:
    1. Text is preprocessed
    2. Converted to TF-IDF features
    3. Model predicts spam or ham
    4. Returns confidence score
    """)
    
    st.markdown("---")
    st.markdown("### 🎯 Try It Yourself!")
    st.markdown("""
    Head to the **Test Classifier** tab and try these examples:
    - "Congratulations! You won $1 million!"
    - "Meeting at 3pm tomorrow in conference room A"
    - "Click here for FREE prizes NOW!"
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Built with Streamlit, scikit-learn, and Machine Learning ❤️</p>
</div>
""", unsafe_allow_html=True)
