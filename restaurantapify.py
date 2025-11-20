import requests
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# ============================
# Apify dataset API URL
URL = "https://api.apify.com/v2/datasets/uRH9tsodROHED0gdc/items?token=apify_api_mSRvq5fRnUKxZNnAbbLVVvYwWkaGUu239nXb"
# ============================

def fetch_reviews(url):
    """Fetch reviews from the Apify dataset and return them as a single string."""
    response = requests.get(url)
    if response.status_code != 200:
        raise ValueError(f"Failed to fetch data. Status code: {response.status_code}")

    data = response.json()

    if not data:
        raise ValueError("No reviews found in dataset!")

    # Extract the "text" field and ignore None or empty values
    reviews_texts = [r["text"] for r in data if "text" in r and r["text"]]
    
    if not reviews_texts:
        raise ValueError("No valid review texts found!")

    # Join reviews into a single string
    return "\n".join(reviews_texts)

def main():
    # Fetch reviews dynamically
    reviews_text = fetch_reviews(URL)

    # Setup LLM
    model = OllamaLLM(model="llama3.2")

    # Prompt template
    template = """
You are an expert in reviewing foods. Below are some reviews from a restaurant.

Reviews:
{review}

Question:
{question}
"""
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | model

    print("✅ Reviews loaded! You can now ask questions about the restaurant.")

    # Interactive loop
    while True:
        question = input("\nEnter your question (or 'exit' to quit): ").strip()
        if question.lower() == "exit":
            print("Exiting...")
            break

        # Pass data to LLM
        result = chain.invoke({
            "review": reviews_text,  # matches {review} in template
            "question": question
        })

        print("\nAnswer:")
        print(result)

if __name__ == "__main__":
    main()
