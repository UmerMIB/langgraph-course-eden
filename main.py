from typing import TypedDict, Annotated

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from chains import generate_chain, reflect_chain


class MessageGraph(TypedDict):
    """Type definition for the graph state.
    
    Attributes:
        messages: A list of messages that will be passed between nodes in the graph.
                 Annotated with add_messages to enable message accumulation.
    """
    messages: Annotated[list[BaseMessage], add_messages]


# Constants for node names in the graph
REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessageGraph) -> dict:
    """Generate a new tweet based on the current conversation state.
    
    Args:
        state: Current graph state containing the message history
        
    Returns:
        dict: Updated state with the newly generated tweet message
    """
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessageGraph) -> dict:
    """Analyze and provide feedback on the generated tweet.
    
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


def should_continue(state: MessageGraph) -> str:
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


# Add edges to define the flow between nodes
# Conditional edge from GENERATE to either END or REFLECT based on message count
builder.add_conditional_edges(GENERATE, should_continue)
# Direct edge from REFLECT back to GENERATE to create the feedback loop
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
graph.get_graph().print_ascii()

if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make this tweet better:"
                                    @LangChainAI
            — newly Tool Calling feature is seriously underrated.

            After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

            Made a video covering their newest blog post

                                  """
            )
        ]
    }
    response = graph.invoke(inputs)
    print(response)
