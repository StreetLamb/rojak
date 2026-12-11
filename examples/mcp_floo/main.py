import asyncio
import os
import uuid
from temporalio.client import Client
from rojak.agents import OpenAIAgent, OpenAIAgentActivities
from rojak.client import Rojak
from rojak.types import MCPServerConfig, RetryOptions, RetryPolicy
from rojak.workflows import TaskParams, OrchestratorResponse


async def main():
    client = await Client.connect("localhost:7233")
    rojak = Rojak(client=client, task_queue="tasks")

    agent = OpenAIAgent(
        name="Floo Agent",
        instructions=(
            "You build and run production web apps on Floo. "
            "Use the Floo MCP tools to answer the user's request."
        ),
        retry_options=RetryOptions(retry_policy=RetryPolicy(maximum_attempts=5)),
    )
    openai_activities = OpenAIAgentActivities()
    worker = await rojak.create_worker(
        [openai_activities],
        mcp_servers={
            # Floo's remote MCP server uses Streamable HTTP and
            # authenticates with your Floo API key as a Bearer token.
            "floo": MCPServerConfig(
                type="streamable-http",
                url="https://api.getfloo.com/mcp",
                headers={"Authorization": f"Bearer {os.environ['FLOO_KEY']}"},
            )
        },
    )
    try:
        async with worker:
            response = await rojak.run(
                id=str(uuid.uuid4()),
                task=TaskParams(
                    agent=agent,
                    messages=[
                        {
                            "role": "user",
                            "content": "List my Floo apps and their recent deploys.",
                        }
                    ],
                ),
                type="stateless",
                debug=True,
            )

            assert isinstance(response.result, OrchestratorResponse)

            print(response.result.messages[-1].content)
    finally:
        await rojak.cleanup_mcp()


if __name__ == "__main__":
    asyncio.run(main())
