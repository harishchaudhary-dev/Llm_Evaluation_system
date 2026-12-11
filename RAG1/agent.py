import RAG1.tools as t1
from .prompt import system_agent_prompt
from langchain_openai import ChatOpenAI

from .tools import collecting_info

from langchain.agents import create_agent
from langchain.messages import HumanMessage

from .objects import Answer


llm = ChatOpenAI(model="gpt-4o", temperature=0)


agent = create_agent(
    model=llm,
    tools=[collecting_info],
    system_prompt=system_agent_prompt,
    response_format=Answer
)

def ask(question)->dict:
    """Answer the users question about the pdf"""

    t1.last_reterieved_context = []

    result = agent.invoke(
        {"messages":[HumanMessage(content=question)]}
    )
    structured_response = result["structured_response"]
    return {
        "answer":structured_response.answer,
        "context":structured_response.context
    }

print(ask("what is the diet of Pengiuns"))
