from typing import TypedDict, Annotated

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from learnAIChains import generate_chain, reflect_chain


class MessageGraph(TypedDict):
    """Type definition for the graph state.
    
    Attributes:
        messages: A list of messages that will be passed between nodes in the graph.
                 Annotated with add_messages to enable message accumulation.
    """
    messages: Annotated[list[BaseMessage], add_messages]


REFLECT = "reflect"
GENERATE = "generate"

def generation_node(state: MessageGraph) -> dict:
    """Generate a new AI Learning path based on the current conversation state.
    
    Args:
        state: Current graph state containing the message history
        
    Returns:
        dict: Updated state with the newly generated tweet message
    """
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}

def reflection_node(state: MessageGraph) -> dict:
    """Analyze and provide feedback on the generated AI learning path.
    
    Args:
        state: Current graph state containing the message history
    Returns:
        dict: Updated state with the reflection feedback as a new message
    """
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}

# Initialize the graph with our custom state schema
builder = StateGraph(state_schema=MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)

builder.set_entry_point(GENERATE)

# builder.set_exit_point(END)

def should_continue(state: MessageGraph) -> bool:
    """Determine if the graph should continue processing or end.
    
    Args:
        state: Current graph state containing the message history
        
    Returns:
        str: Either END to terminate the graph or REFLECT to continue processing
             Ends after 6 messages to prevent infinite loops
    """
    
    if len(state["messages"]) > 6:
        return END
    return REFLECT

builder.add_conditional_edges(GENERATE, should_continue)
builder.add_edge(REFLECT, GENERATE)


graph = builder.compile()
print(graph.get_graph().draw_mermaid())
graph.get_graph().print_ascii()

if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make this AI learn plan better:"
                                    
            — Learn Python basics including syntax, data types, and control structures.
            — Study machine learning fundamentals such as supervised and unsupervised learning. 
            — Explore deep learning concepts including neural networks and frameworks like TensorFlow or PyTorch.
            — Work on real-world projects to apply your knowledge and build a portfolio.
            — Participate in online courses and tutorials to stay updated with the latest AI trends.
            — Engage with the AI community through forums, meetups, and conferences to network and learn from others.
            """
            )
        ]
    }
    response = graph.invoke(inputs)
    print(response)