"""
===========================================================================
 Product Marketing -- A Beginner's LangChain Single-Agent Project
===========================================================================

 WHAT THIS PROJECT TEACHES YOU:
   1. How LangChain works (chains, prompts, LLMs, tools, agents)
   2. How to build a SINGLE AGENT that uses tools
   3. How to connect LangChain to OpenAI
   4. How prompt templates shape LLM output
   5. How an agent "thinks" using a tool-calling loop

 HOW LANGCHAIN WORKS (the big picture):
   LangChain is a framework that makes it easy to build LLM-powered apps.

     [User Input] --> [Prompt Template] --> [LLM (GPT)] --> [Output]

   - Prompt Template : A reusable template with placeholders (like a form)
   - LLM            : The AI model that generates text (OpenAI GPT)
   - Output         : The generated response

 WHAT IS AN AGENT?
   An agent is an LLM that can USE TOOLS and DECIDE what to do next.
   Unlike a simple chain (input -> LLM -> output), an agent can:
     1. Think about what it needs to do
     2. Pick a tool to use
     3. Use the tool and see the result
     4. Decide if it needs more steps or if it's done

   This is the tool-calling loop:
     THINK -> ACT -> OBSERVE -> THINK -> ... -> FINAL ANSWER

 HOW THIS PROJECT FLOWS:
   1. User provides an email idea (e.g., "thank my team for Q4 results")
   2. Agent calls prod_desc tool   -> creates a formal product description draft
   3. Agent calls marketing_campaign tool -> rewrites it to sound compelling
   4. Agent returns the final compelling marketing campaign content to the user

 KEY LANGCHAIN COMPONENTS USED:
   - ChatOpenAI      : LLM wrapper that sends prompts to OpenAI's GPT API
   - PromptTemplate  : Template with {placeholders} filled before sending to LLM
   - @tool decorator : Turns a Python function into a tool the agent can call
   - create_agent    : Wires LLM + tools + system prompt into a runnable agent

 SETUP:
   1. pip install -r requirements.txt
   2. Copy .env.example to .env and add your OpenAI API key
   3. python prod_desc_writer.py

 See langchain_tutorial.md for a full beginner's guide to LangChain.
 See architecture_diagram.drawio for a visual diagram of this project.
===========================================================================
"""

import logging
import sys
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("Product Description Writer Agent")

logger.info("Starting Product Description Writer Agent...")

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key or api_key.startswith("sk-your"):
    logger.error("OPENAI_API_KEY not set! Copy .env.example to .env and add your key.")
    sys.exit(1)

logger.info("API key loaded successfully")
logger.info("All LangChain components imported")
logger.info("Initializing the LLM (OpenAI GPT)...")

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.7,
    verbose=True,
)

logger.info("LLM initialized: model=gpt-4.1-mini, temperature=0.7")
logger.info("Defining agent tools...")


@tool
def prod_desc(product_description_idea: str) -> str:
    """
    Creates a structured product description draft from a brief idea or topic.
    Use this tool FIRST when the user provides an product description idea.
    Input should be the user's product description idea or topic.
    Returns a formal product description draft with subject, greeting, body, and closing.
    """
    logger.info(f"[Tool: prod_desc] Received product_description_idea: '{product_description_idea}'")

    draft_prompt = PromptTemplate(
        input_variables=["product_description_idea"],
        template="""You are a professional email writer.
Given the following idea, write a structured email draft.

Idea: {product_description_idea}

Write the product description with:
- Carefully analyze the product name and all listed features.
- Write in a professional, human-readable, and informative tone.
- Clearly explain the product’s purpose, functionality, and practical benefits.
- Organize the content naturally so it reads smoothly and professionally.
- Ensure the description is suitable for product catalogues, e-commerce listings, brochures, or technical documentation.
- Incorporate all provided features naturally without sounding repetitive.
- Focus on usability, quality, performance, and customer value.

Return ONLY the product description, nothing else.""",
    )

    formatted_prompt = draft_prompt.format(product_description_idea=product_description_idea)
    logger.info("[Tool: prod_desc] Sending prompt to LLM...")

    response = llm.invoke(formatted_prompt)

    logger.info("[Tool: prod_desc] Draft created successfully!")
    return response.content


@tool
def marketing_campaign(marketing_draft: str) -> str:
    """
    Takes a formal product description draft and rewrites it to sound more human,
    warm, and natural while keeping the core message intact.
    Use this tool AFTER prod_desc to make the product description sound natural.
    Input should be the full product description draft text.
    Returns a humanized version of the product description.
    """
    logger.info("[Tool: marketing_campaign] Creating marketing campaign draft...")

    market_draft_prompt = PromptTemplate(
        input_variables=["marketing_draft"],
        template="""You are a creative Marketing Copywriter skilled at transforming formal product descriptions into persuasive and emotionally engaging marketing content.


- Create a strong emotional connection with the target audience.
- Highlight the product’s value, lifestyle benefits, uniqueness, and overall experience.
- Use energetic, engaging, and customer-focused language.
- Make the product feel exciting, useful, and desirable.
- Keep the content concise, persuasive, and easy to read.

Your response must include:
1. A catchy and memorable headline
2. 2–3 short persuasive paragraphs
3. A strong and motivating call-to-action

Marketing draft:
{marketing_draft}

Return ONLY the Marketing Campaign content, nothing else.""",
    )

    formatted_prompt = market_draft_prompt.format(marketing_draft=marketing_draft)
    logger.info("[Tool: marketing_campaign] Sending to LLM for humanization...")

    response = llm.invoke(formatted_prompt)

    logger.info("[Tool: marketing_campaign] Marketing campaign content created successfully!")
    return response.content


tools = [prod_desc, marketing_campaign]
logger.info(f"Tools registered: {[t.name for t in tools]}")
logger.info("Creating the agent...")

SYSTEM_PROMPT = """You are a Marketing Campaign assistant. Your job is to help users create compelling, human-sounding marketing campaign content.

When the user gives you an email idea, follow these steps:
1. First, use the prod_desc tool to create a structured product description draft.
2. Then, use the marketing_campaign tool to make the compelling marketing copy sound more human and engaging.
3. Return Catchy marketing headline.

Always use both tools in order: create Product Description, then create Marketing Campaign."""

agent_graph = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    debug=True,
)

logger.info("Agent created and ready to run!")


def run_marketing_campaign(prod_desc_idea: str) -> str:
    """
    Main function to run the marketing campaign agent.

    Args:
        prod_desc_idea: A brief description of the product description you want to create.
                         Example: "a new line of organic skincare products"

    Returns:
        A compelling, natural-sounding marketing campaign content.
    """
    logger.info("=" * 60)
    logger.info(f"USER'S PRODUCT DESCRIPTION IDEA: {prod_desc_idea}")
    logger.info("=" * 60)
    logger.info("Agent is now thinking... watch the tool-calling loop below!")
    logger.info("-" * 60)

    result = agent_graph.invoke(
        {"messages": [HumanMessage(content=prod_desc_idea)]}
    )

    final_marketing_campaign = result["messages"][-1].content

    logger.info("-" * 60)
    logger.info("Agent finished! Here's your compelling marketing campaign content:")
    logger.info("=" * 60)

    return final_marketing_campaign


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  MARKETING CAMPAIGN AGENT")
    print("  Powered by LangChain + OpenAI")
    print("=" * 60)
    print("\nDescribe the product description you want to create, and the agent will")
    print("create a compelling, human-sounding marketing campaign content for you.\n")
    print("Type 'quit' to exit.\n")

    while True:
        prod_desc_idea = input("Your product description idea: ").strip()

        if not prod_desc_idea:
            print("Please enter a product description idea.\n")
            continue

        if prod_desc_idea.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Happy Marketing!")
            break

        try:
            compelling_marketing_campaign = run_marketing_campaign(prod_desc_idea)

            print("\n" + "=" * 60)
            print("YOUR Compelling MARKETING CAMPAIGN CONTENT:")
            print("=" * 60)
            print(compelling_marketing_campaign)
            print("=" * 60 + "\n")

        except Exception as e:
            logger.error(f"Something went wrong: {e}")
            print(f"\nError: {e}")
            print("Please check your API key and try again.\n")
