import ChatItem from "./ChatItem";

function ChatHistory({ history }) {
  return (
    <div className="mt-6 space-y-2">

      {history.map((chat) => (
        <ChatItem
          key={chat.id}
          title={chat.title}
        />
      ))}

    </div>
  );
}

export default ChatHistory;