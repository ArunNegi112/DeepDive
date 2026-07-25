import { useEffect, useState } from "react";
import Sidebar from "./components/Sidebar";
import ChatArea from "./components/ChatArea";
import Login from "./components/Login";

function App() {
  const [isAuthed, setIsAuthed] = useState(
    () => !!localStorage.getItem("access_token")
  );

  const [messages, setMessages] = useState([]);
  const [threadId, setThreadId] = useState(crypto.randomUUID());

  const [history, setHistory] = useState(() => {
    const saved = localStorage.getItem("chatHistory");
    return saved ? JSON.parse(saved) : [];
  });

  useEffect(() => {
    localStorage.setItem("chatHistory", JSON.stringify(history));
  }, [history]);

  const handleNewChat = () => {
    if (messages.length > 0) {
      setHistory((prev) => [
        {
          id: threadId,
          title:
            messages[0].text.length > 30
              ? messages[0].text.slice(0, 30) + "..."
              : messages[0].text,
          messages,
        },
        ...prev,
      ]);
    }

    setMessages([]);
    setThreadId(crypto.randomUUID());
  };

  const handleLogout = () => {
    localStorage.removeItem("access_token");
    setIsAuthed(false);
    setMessages([]);
    setThreadId(crypto.randomUUID());
  };

  if (!isAuthed) {
    return <Login onAuth={() => setIsAuthed(true)} />;
  }

  return (
    <div className="flex">
      <Sidebar
        history={history}
        onNewChat={handleNewChat}
        onLogout={handleLogout}
      />

      <div className="flex-1">
        <ChatArea
          messages={messages}
          setMessages={setMessages}
          threadId={threadId}
        />
      </div>
    </div>
  );
}

export default App;