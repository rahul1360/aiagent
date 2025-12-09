import os
from dotenv import load_dotenv
from google import genai
from typing import List, Dict, Any
import json
import time

class AIAgent:
    """An intelligent AI agent that can have conversations and remember context"""
    
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.conversation_history: List[Dict[str, str]] = []
        self.system_prompt = """You are a helpful AI assistant. You can:
        1. Answer questions accurately
        2. Help with coding problems
        3. Provide explanations and research
        4. Remember context from our conversation
        Be concise but thorough in your responses."""
    
    def add_to_history(self, role: str, content: str):
        """Add a message to conversation history"""
        self.conversation_history.append({
            "role": role,
            "content": content
        })
    
    def get_context(self) -> str:
        """Get conversation context as a formatted string"""
        if not self.conversation_history:
            return self.system_prompt
        
        context = self.system_prompt + "\n\nConversation History:\n"
        for msg in self.conversation_history[-5:]:  # Last 5 messages for context
            context += f"{msg['role'].upper()}: {msg['content']}\n"
        return context
    
    def chat(self, user_message: str, max_retries: int = 3) -> Dict[str, Any]:
        """Send a message and get a response with automatic retry on rate limits"""
        
        for attempt in range(max_retries):
            try:
                # Add user message to history
                self.add_to_history("user", user_message)
                
                # Build prompt with context
                full_prompt = f"{self.get_context()}\n\nUSER: {user_message}\nASSISTANT:"
                
                # Get response from Gemini
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=full_prompt
                )
                
                # Extract response text
                assistant_message = response.text
                
                # Add assistant response to history
                self.add_to_history("assistant", assistant_message)
                
                # Return structured response
                return {
                    "success": True,
                    "message": assistant_message,
                    "prompt_tokens": response.usage_metadata.prompt_token_count,
                    "response_tokens": response.usage_metadata.candidates_token_count,
                    "total_tokens": response.usage_metadata.total_token_count
                }
                
            except Exception as e:
                error_str = str(e)
                
                # Check if it's a rate limit error
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if attempt < max_retries - 1:
                        wait_time = (attempt + 1) * 5  # 5, 10, 15 seconds
                        print(f"\n⏳ Rate limit hit. Waiting {wait_time} seconds before retry {attempt + 2}/{max_retries}...")
                        time.sleep(wait_time)
                        continue
                    else:
                        return {
                            "success": False,
                            "error": "Rate limit exceeded. Please wait a few minutes and try again.",
                            "error_type": "RateLimitError",
                            "details": "Free tier limits: 15 requests/min, 1500 requests/day"
                        }
                else:
                    # Remove the user message from history if there was an error
                    if self.conversation_history and self.conversation_history[-1]["role"] == "user":
                        self.conversation_history.pop()
                    
                    return {
                        "success": False,
                        "error": str(e),
                        "error_type": type(e).__name__
                    }
        
        return {
            "success": False,
            "error": "Max retries exceeded",
            "error_type": "MaxRetriesError"
        }
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        print("✓ Conversation history cleared")
    
    def show_history(self):
        """Display conversation history"""
        if not self.conversation_history:
            print("No conversation history yet.")
            return
        
        print("\n=== Conversation History ===")
        for i, msg in enumerate(self.conversation_history, 1):
            print(f"\n[{i}] {msg['role'].upper()}:")
            print(msg['content'][:200] + "..." if len(msg['content']) > 200 else msg['content'])
    
    def save_conversation(self, filename: str = "conversation.json"):
        """Save conversation to a JSON file"""
        try:
            with open(filename, 'w') as f:
                json.dump(self.conversation_history, f, indent=2)
            print(f"✓ Conversation saved to {filename}")
        except Exception as e:
            print(f"✗ Error saving conversation: {e}")
    
    def load_conversation(self, filename: str = "conversation.json"):
        """Load conversation from a JSON file"""
        try:
            with open(filename, 'r') as f:
                self.conversation_history = json.load(f)
            print(f"✓ Conversation loaded from {filename}")
        except FileNotFoundError:
            print(f"✗ File {filename} not found")
        except Exception as e:
            print(f"✗ Error loading conversation: {e}")


def print_response(result: Dict[str, Any]):
    """Pretty print the agent's response"""
    if result["success"]:
        print("\n" + "="*60)
        print("🤖 AI Assistant:")
        print("="*60)
        print(result["message"])
        print("\n" + "-"*60)
        print(f"📊 Token Usage:")
        print(f"   Prompt: {result['prompt_tokens']} | Response: {result['response_tokens']} | Total: {result['total_tokens']}")
        print("-"*60 + "\n")
    else:
        print(f"\n✗ Error: {result['error']}")
        print(f"   Type: {result['error_type']}")
        if "details" in result:
            print(f"   Details: {result['details']}")
        print()


def interactive_mode(agent: AIAgent):
    """Run the agent in interactive chat mode"""
    print("\n" + "="*60)
    print("🚀 AI Agent - Interactive Mode")
    print("="*60)
    print("Commands:")
    print("  'exit' or 'quit' - Exit the program")
    print("  'clear' - Clear conversation history")
    print("  'history' - Show conversation history")
    print("  'save' - Save conversation to file")
    print("  'load' - Load conversation from file")
    print("="*60 + "\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['exit', 'quit']:
                print("\n👋 Goodbye!")
                break
            elif user_input.lower() == 'clear':
                agent.clear_history()
                continue
            elif user_input.lower() == 'history':
                agent.show_history()
                continue
            elif user_input.lower() == 'save':
                agent.save_conversation()
                continue
            elif user_input.lower() == 'load':
                agent.load_conversation()
                continue
            
            # Get AI response
            result = agent.chat(user_input)
            print_response(result)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n✗ Unexpected error: {e}")


def demo_mode(agent: AIAgent):
    """Run a demo with predefined questions"""
    print("\n" + "="*60)
    print("🎯 AI Agent - Demo Mode")
    print("="*60 + "\n")
    
    demo_questions = [
        "What is artificial intelligence?",
        "Can you explain what makes you an 'agentic' AI?",
        "What were we just talking about?",  # Tests context memory
        "Write a simple Python function to calculate factorial"
    ]
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n[Demo Question {i}] You: {question}")
        result = agent.chat(question)
        print_response(result)
        
        if i < len(demo_questions):
            input("Press Enter for next question...")
    
    print("\n✓ Demo complete!")


def main():
    """Main function to run the AI agent"""
    # Load environment variables
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    
    # Validate API key
    if not api_key:
        print("✗ Error: GEMINI_API_KEY not found in environment variables")
        print("Please create a .env file with your API key:")
        print("GEMINI_API_KEY=your_api_key_here")
        return
    
    print(f"✓ API Key loaded: {api_key[:10]}...{api_key[-4:]}")
    
    # Create AI agent
    agent = AIAgent(api_key=api_key)
    
    # Choose mode
    print("\nChoose mode:")
    print("1. Interactive Chat")
    print("2. Demo Mode")
    
    try:
        choice = input("\nEnter choice (1 or 2): ").strip()
        
        if choice == "1":
            interactive_mode(agent)
        elif choice == "2":
            demo_mode(agent)
        else:
            print("Invalid choice. Running interactive mode by default.")
            interactive_mode(agent)
            
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")


if __name__ == "__main__":
    main()
    