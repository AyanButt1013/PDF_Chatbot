# ─── Imports ────────────────────────────────────────────────────────────────
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

import panel as pn
import param

pn.extension()

# ─── Load DB ────────────────────────────────────────────────────────────────
def load_db(file, k=4):
    loader = PyPDFLoader(file)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = DocArrayInMemorySearch.from_documents(docs, embeddings)
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": k})

    llm = ChatOllama(model="llama3")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant. Use the following context to answer the question.
If you don't know the answer, say you don't know. Be concise (3 sentences max).

Context: {context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {
            "context": lambda x: format_docs(retriever.invoke(x["question"])),
            "question": lambda x: x["question"],
            "chat_history": lambda x: x.get("chat_history", []),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    store = {}

    def get_session_history(session_id):
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    qa = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )

    return qa, retriever


# ─── Chatbot Class ───────────────────────────────────────────────────────────
class cbfs(param.Parameterized):
    # param.List triggers watchers when reassigned — we use this as the reactive signal
    chat_history = param.List([])
    db_response  = param.List([])

    def __init__(self, **params):
        super().__init__(**params)
        self.session_id  = "session_0"
        self.loaded_file = "MECHANICAL_ENGINEERS_HANDBOOK.pdf"
        self.qa, self.retriever = load_db(self.loaded_file)

        # chat_pane is the live Panel Column that we append rows into
        self.chat_pane = pn.Column(
            pn.pane.Str("No conversation yet. Ask something above."),
            scroll=True,
            height=400,
            sizing_mode="stretch_width",
        )

    def call_load_db(self, count):
        if count == 0 or file_input.value is None:
            return pn.pane.Markdown(f"**Loaded:** {self.loaded_file}")
        file_input.save("temp.pdf")
        self.loaded_file = file_input.filename
        button_load.button_style = "outline"
        self.qa, self.retriever = load_db("temp.pdf")
        button_load.button_style = "solid"
        self.clr_history()
        return pn.pane.Markdown(f"**Loaded:** {self.loaded_file}")

    def convchain(self, query):
        if not query:
            return

        # Show a thinking indicator
        thinking = pn.Row(
            pn.pane.Markdown("*ChatBot: thinking...*",
                             styles={'color': 'gray'}, width=600)
        )
        if len(self.chat_pane) == 1 and isinstance(self.chat_pane[0], pn.pane.Str):
            self.chat_pane.clear()   # remove placeholder on first message
        self.chat_pane.append(pn.Row(
            pn.pane.Markdown(f"**User:** {query}", width=600)
        ))
        self.chat_pane.append(thinking)

        config = {"configurable": {"session_id": self.session_id}}
        result = self.qa.invoke({"question": query}, config=config)
        source_docs = self.retriever.invoke(query)

        # Replace thinking indicator with actual answer
        self.chat_pane.remove(thinking)
        self.chat_pane.append(pn.Row(
            pn.pane.Markdown(
                f"**ChatBot:** {result}", width=600,
                styles={'background-color': '#F6F6F6', 'padding': '8px',
                        'border-radius': '4px'}
            )
        ))

        # Update reactive params to trigger watchers on other tabs
        self.chat_history = self.chat_history + [(query, result)]
        self.db_response  = source_docs

    @param.depends('db_response')
    def get_sources(self):
        if not self.db_response:
            return pn.pane.Markdown("*No sources retrieved yet.*")
        rows = [pn.pane.Markdown("**Source documents:**",
                styles={'background-color': '#F6F6F6'})]
        for doc in self.db_response:
            rows.append(pn.pane.Str(str(doc), width=600))
        return pn.WidgetBox(*rows, scroll=True)

    @param.depends('chat_history')
    def get_chat_history(self):
        if not self.chat_history:
            return pn.WidgetBox(pn.pane.Str("No history yet."), scroll=True)
        rows = [pn.pane.Markdown("**Chat History:**",
                styles={'background-color': '#F6F6F6'})]
        for i, (q, a) in enumerate(self.chat_history, 1):
            rows.append(pn.pane.Str(f"[{i}] Q: {q}\n    A: {a}"))
        return pn.WidgetBox(*rows, scroll=True)

    def clr_history(self, event=None):
        self.chat_history = []
        self.db_response  = []
        self.session_id   = f"session_{id(event)}"
        self.chat_pane.clear()
        self.chat_pane.append(
            pn.pane.Str("No conversation yet. Ask something above.")
        )


# ─── UI ─────────────────────────────────────────────────────────────────────
cb = cbfs()

file_input          = pn.widgets.FileInput(accept='.pdf')
button_load         = pn.widgets.Button(name="Load PDF", button_type='primary')
button_clearhistory = pn.widgets.Button(name="Clear History", button_type='warning')
button_send         = pn.widgets.Button(name="Send", button_type='success')
inp                 = pn.widgets.TextInput(
    placeholder='Ask something about your PDF…', width=480
)

# ─── Event Handlers ──────────────────────────────────────────────────────────
def on_send(event):
    query = inp.value.strip()
    if query:
        inp.value = ''
        cb.convchain(query)

button_send.on_click(on_send)
button_clearhistory.on_click(cb.clr_history)
bound_button_load = pn.bind(cb.call_load_db, button_load.param.clicks)

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab1 = pn.Column(
    pn.Row(inp, button_send),
    pn.layout.Divider(),
    cb.chat_pane,           # ← direct reference, Panel tracks appends reactively
    sizing_mode="stretch_width",
)
tab2 = pn.Column(
    pn.panel(cb.get_sources),
    sizing_mode="stretch_width",
)
tab3 = pn.Column(
    pn.panel(cb.get_chat_history),
    sizing_mode="stretch_width",
)
tab4 = pn.Column(
    pn.Row(file_input, button_load, bound_button_load),
    pn.Row(
        button_clearhistory,
        pn.pane.Markdown("Clears chat history and starts a fresh session.")
    ),
    pn.layout.Divider(),
    sizing_mode="stretch_width",
)

dashboard = pn.Column(
    pn.pane.Markdown('# PDF Chatbot — Llama3 + Ollama'),
    pn.Tabs(
        ('Conversation',  tab1),
        ('Sources',       tab2),
        ('Chat History',  tab3),
        ('Configure',     tab4),
    ),
    sizing_mode="stretch_width",
)

dashboard.servable()