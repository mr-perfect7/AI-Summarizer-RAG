from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
data = PyPDFLoader("documentLoaders/resume.pdf")
docs = data.load()

model = ChatMistralAI(model = "mistral-small-2506")

template = ChatPromptTemplate(
    [
        ("system","You are a pdf summerizer."),
        ("human","{data}")
    ]
)
prompt = template.format_messages(data=docs)
result = model.invoke(prompt)
print(result.content)