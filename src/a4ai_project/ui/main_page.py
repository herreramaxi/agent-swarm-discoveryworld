import sqlite3
from pathlib import Path
from urllib.parse import quote

import gradio as gr

# The notebook writes this file. Blackboard() also builds the router, which
# needs OPENROUTER_API_KEY, so a read-only page opens the database itself.
DB = Path(__file__).resolve().parents[3] / "notebooks" / "blackboard.sqlite"


def get_role(author: str):
    if author == "user":
        return "user"
    # if author == "system":
    #     return "system"
    return "assistant"


def read_messages():
    if not DB.exists():
        return [{"role": "system", "content": f"No database at {DB}"}]
    uri = "file:" + quote(DB.resolve().as_posix(), safe="/:") + "?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=1) as connection:
        rows = connection.execute(
            "SELECT id, author, body, created_at FROM messages ORDER BY id"
        ).fetchall()
    messages = []
    for message_id, author, body, created_at in rows:
        when = created_at[11:19]
        messages.append({
            "role": get_role(author),
            "content": f"**{author}** · {when} · #{message_id}\n\n{body}",
        })
    return messages

def render_main_page():
    with gr.Blocks(
        title="Blackboard",
        fill_height=True,
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Chatbot(
            read_messages,
            every=2,
            label="Blackboard",
            show_label=False,
            layout="panel",
            scale=1,
            height=640,
            group_consecutive_messages=False,
            feedback_options=[],
            buttons=[],
            placeholder="Waiting for blackboard messages.",
        )

    demo.launch(server_name="127.0.0.1", server_port=7861)


if __name__ == "__main__":
    render_main_page()