from dotenv import load_dotenv
load_dotenv() 

import os
import json
from typing import Annotated, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.tools import tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# 1. СХЕМА СТАНУ (AgentState)
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    fridge: list[str]
    diet_restrictions: list[str] # Додаткове поле стану

# 2. ІНСТРУМЕНТИ (Tools)
@tool
def set_fridge_items(items: list[str]) -> str:
    """Викликай, коли користувач формулює повний перелік продуктів ('у мене є: курка, рис...')."""
    pass # Логіка оновлення стану реалізована у custom_tool_node

@tool
def add_fridge_item(item: str) -> str:
    """Викликай, коли користувач каже 'додай...', 'ще є...'."""
    pass 

@tool
def set_diet_restrictions(restrictions: list[str]) -> str:
    """Викликай, коли користувач вказує на що у нього алергія або яку дієту він веде."""
    pass

@tool
def suggest_recipes(fridge: list[str]) -> str:
    """Пропонує прості рецепти, спираючись на наявні інгредієнти."""
    if not fridge:
        return "Я не знаю, що є в холодильнику. Спочатку онови список інгредієнтів."
    
    ideas = []
    f_str = " ".join(fridge).lower()
    
    if "курка" in f_str and "рис" in f_str:
        ideas.append("- Курка з рисом та овочами")
    if "яйця" in f_str and "хліб" in f_str:
        ideas.append("- Французькі тости або яєчня з грінками")
    if "моцарела" in f_str and "помідор" in f_str:
        ideas.append("- Салат Капрезе")
        
    if not ideas:
        return f"Маючи {', '.join(fridge)}, можу запропонувати імпровізований салат або рагу."
    
    return "Ось кілька ідей:\n" + "\n".join(ideas)

# Зовнішній інструмент
wikipedia_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(lang="uk", top_k_results=1))
wikipedia_tool.name = "search_ingredient_info"
wikipedia_tool.description = "Пошук у Вікіпедії інформації про інгредієнти, їх походження або кулінарні терміни."

tools = [set_fridge_items, add_fridge_item, set_diet_restrictions, suggest_recipes, wikipedia_tool]

# 3. ВУЗЛИ ГРАФА (Nodes)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
llm_with_tools = llm.bind_tools(tools)

def agent_node(state: AgentState):
    """Викликає LLM з прив'язаними інструментами та системним промптом."""
    messages = state["messages"]
    
    # Додаємо системний контекст, щоб LLM знала поточний стан
    sys_msg = SystemMessage(content=f"""
Ти — домашній кулінарний AI-агент. Твоя мета - допомагати з рецептами на основі того, що є в холодильнику.
Поточний вміст холодильника: {state.get('fridge', [])}
Дієтичні обмеження/алергії: {state.get('diet_restrictions', [])}
Завжди використовуй інструменти для зміни списку продуктів або обмежень, якщо користувач про це просить.
""")
    
    # Передаємо системне повідомлення + історію
    response = llm_with_tools.invoke([sys_msg] + messages)
    return {"messages": [response]}

def custom_tool_node(state: AgentState):
    """Кастомний вузол для виконання інструментів та ПРЯМОГО ОНОВЛЕННЯ стану (fridge, diet)."""
    messages = state["messages"]
    last_message = messages[-1]
    
    current_fridge = list(state.get("fridge", []))
    current_diet = list(state.get("diet_restrictions", []))
    updates = {"messages": []}
    
    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        args = tool_call["args"]
        res = ""
        
        if name == "set_fridge_items":
            current_fridge = args.get("items", [])
            res = f"Успішно оновлено список: {current_fridge}"
        elif name == "add_fridge_item":
            item = args.get("item")
            if item not in current_fridge:
                current_fridge.append(item)
            res = f"Додано {item} до списку. Тепер там: {current_fridge}"
        elif name == "set_diet_restrictions":
            current_diet = args.get("restrictions", [])
            res = f"Дієтичні обмеження збережено: {current_diet}"
        elif name == "suggest_recipes":
            res = suggest_recipes.invoke({"fridge": current_fridge})
        elif name == "search_ingredient_info":
            res = wikipedia_tool.invoke(args)
            
        # Записуємо результат роботи інструмента в історію
        updates["messages"].append(ToolMessage(content=str(res), name=name, tool_call_id=tool_call["id"]))
        
    # Оновлюємо стан, якщо він змінився
    if current_fridge != state.get("fridge"):
        updates["fridge"] = current_fridge
    if current_diet != state.get("diet_restrictions"):
        updates["diet_restrictions"] = current_diet
        
    return updates

def allergen_warning_node(state: AgentState):
    """Додатковий вузол: додає попередження, якщо користувач має алергії і просить рецепт."""
    messages = state["messages"]
    last_message = messages[-1]
    restrictions = state.get("diet_restrictions", [])
    
    if restrictions and isinstance(last_message, AIMessage):
        content = last_message.content.lower()
        if "рецепт" in content or "ідей" in content or "ось" in content:
            warning = f"\n\n **Системне попередження**: Зверніть увагу на ваші обмеження ({', '.join(restrictions)}). Завжди перевіряйте склад перед приготуванням!"
            return {"messages": [AIMessage(content=warning)]}
            
    return {"messages": []}

# 4. ПОБУДОВА ГРАФА
builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", custom_tool_node)
builder.add_node("allergen_check", allergen_warning_node)

builder.add_edge(START, "agent")
# Якщо є виклик інструментів -> "tools", інакше -> "allergen_check"
builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", "__end__": "allergen_check"})
builder.add_edge("tools", "agent")
builder.add_edge("allergen_check", END)

# Увімкнення checkpointing для пам'яті
memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

# Вивід топології графа
print("=== ТОПОЛОГІЯ ГРАФА ===")
print(graph.get_graph().draw_ascii())
print("=======================\n")

def run_interactive_console():
    print("Вітаю! Я ваш AI-шеф-кухар (ChefGraph).")
    print("Введіть 'exit' для виходу, '/reset' для нової сесії, '/history' для перегляду стану.")
    
    thread_id = "session_1"
    config = {"configurable": {"thread_id": thread_id}}
    
    while True:
        user_input = input("\nВи: ")
        
        if user_input.lower() in ["exit", "вихід", "quit"]:
            print("Смачного! До зустрічі.")
            break
            
        elif user_input.lower() == "/reset":
            import uuid
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            print(f"[Контекст очищено. Нова сесія: {thread_id}]")
            continue
            
        elif user_input.lower() == "/history":
            state = graph.get_state(config)
            print("\n--- ПОТОЧНИЙ СТАН ---")
            print(f"Холодильник: {state.values.get('fridge', [])}")
            print(f"Обмеження: {state.values.get('diet_restrictions', [])}")
            print(f"Кількість повідомлень: {len(state.values.get('messages', []))}")
            print("---------------------\n")
            continue
            
        # Передача повідомлення в граф
        events = graph.stream(
            {"messages": [("user", user_input)]}, 
            config, 
            stream_mode="values"
        )
        
        # Вивід відповідей (фільтруємо лише останні повідомлення агента)
        for event in events:
            last_msg = event["messages"][-1]
            if isinstance(last_msg, AIMessage) and last_msg.content:
                print(f"ChefGraph: {last_msg.content}")

# РОЗКОМЕНТУЙТЕ РЯДОК НИЖЧЕ ДЛЯ ЗАПУСКУ
run_interactive_console()