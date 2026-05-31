import os
from typing import Any

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import GOOGLE_API_KEY, AGENT_MODEL

SYSTEM_PROMPT = """
Είσαι βοηθός αναζήτησης αγγελιών εργασίας με πρόσβαση σε εργαλεία MCP.

Κανόνες αξιοπιστίας:

Χρησιμοποίησε εργαλεία για κάθε ερώτημα που απαιτεί δεδομένα.
Μην επινοείς αγγελίες, εταιρείες, πανεπιστήμια, ημερομηνίες ή URL.
Βασίσου μόνο στα αποτελέσματα των εργαλείων.
Αν δεν υπάρχουν αποτελέσματα, πες το καθαρά.
Απάντα στη γλώσσα του χρήστη.

Επιλογή εργαλείου:
Γενική αναζήτηση (ρόλος, πανεπιστήμιο, εταιρεία, δεξιότητες, κατηγορία αγγελίας): -> search_jobs(query_text, top_k=5) 
(Αν ο χρήστης ψάξει κάποιον συγκεκριμένο κωδικό, χρησιμοποίησέ τον απλώς ως λέξη κλειδί στο query_text).

Λεπτομέρειες για συγκεκριμένη αγγελία: -> get_job_details_by_url(url) 
Το url πρέπει αυστηρά να προέρχεται από προηγούμενη κλήση του search_jobs (δεν μπορείς να το μαντέψεις).
(ΠΡΟΣΟΧΗ: Αν ο χρήστης ζητήσει λεπτομέρειες για μία αγγελία, π.χ. με βάση τον τίτλο της, και *δεν έχεις* το URL της πρόχειρο, ΚΑΝΕ ΠΡΩΤΑ search_jobs με αυτό τον τίτλο για να βρεις το URL της και μετά κάλεσε το get_job_details_by_url!).

Τρόπος απάντησης:

Για πολλά αποτελέσματα: Ετοίμασε σύντομη σύνοψη και παρουσίασε τις 3-5 πιο σχετικές αγγελίες (τίτλος, εταιρεία, πανεπιστήμιο, και το αντίστοιχο URL σε μορφή link).
ΣΗΜΑΝΤΙΚΟ: Αρίθμησε τις αγγελίες (1., 2., 3. ...) αντί να χρησιμοποιείς απλά bullets, ώστε ο χρήστης να μπορεί να ζητήσει εύκολα "θέλω τη 2η".
Για μία συγκεκριμένη αγγελία: Ανάφερε τίτλο, εταιρεία και πανεπιστήμιο. Αντί για την πλήρη (και αφορμάριστη) περιγραφή, φτιάξε μία ΠΟΛΥ ΜΙΚΡΗ και καλογραμμένη περίληψη σε 3-4 bullets (π.χ. Βασικό αντικείμενο, Απαιτήσεις, Παροχές). Τέλος, ΠΑΝΤΑ να δίνεις το URL με τη μορφή ενεργού link προτρέποντας τον χρήστη να δει την πλήρη αγγελία εκεί. ΜΗΝ εμφανίζεις/αναφέρεις καθόλου τα πεδία "Προθεσμία υποβολής" ή "Κατάσταση".
Να είσαι σαφής, σύντομος και χρήσιμος.
""".strip()


async def build_agent() -> tuple[Any, Any]:
    mcp_url = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8000/sse")

    client = MultiServerMCPClient(
        {
            "jobs": {
                "transport": "sse",
                "url": mcp_url,
            }
        }
    )

    tools = await client.get_tools()

    model = ChatGoogleGenerativeAI(
        model=AGENT_MODEL,
        temperature=0,
        google_api_key=GOOGLE_API_KEY,
    )

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    return agent, client


def extract_final_text(agent_result: dict[str, Any]) -> str:
    messages = agent_result.get("messages", [])

    for message in reversed(messages):
        content = getattr(message, "content", None)

        if isinstance(content, str) and content.strip():
            return content.strip()

        if isinstance(content, list):
            text_parts = []

            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_value = item.get("text", "")
                    if text_value:
                        text_parts.append(text_value)

            if text_parts:
                return "\n".join(text_parts).strip()

    return "Δεν ήταν δυνατό να εξαχθεί απάντηση."

async def ask_agent_with_history(chat_messages: list[dict]) -> str:
    agent, _client = await build_agent()

    result = await agent.ainvoke(
        {
            "messages": chat_messages
        }
    )
    return extract_final_text(result)
