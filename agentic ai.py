from google import genai

client = genai.Client(api_key="AIzaSyCBJ4WRlJf81xJxuzi5_Tdu2uXSMC_MgAE")

# Initialize chat session
chat = client.chats.create(model="gemini-flash-lite-latest")

print("--- AI Chatbot Started (Type 'exit' or 'quit' to stop) ---")

while True:
    user_input = input("You: ")
    
    if user_input.lower() in ["exit", "quit"]:
        print("Chatbot: Goodbye!")
        break
        
    try:
        response = chat.send_message(user_input)
        print(f"AI: {response.text}")
        
        # Optionally save the conversation to a file
        with open("chat_history.txt", "a", encoding="utf-8") as f:
            f.write(f"You: {user_input}\nAI: {response.text}\n\n")
            
    except Exception as e:
        print(f"An error occurred: {e}")
