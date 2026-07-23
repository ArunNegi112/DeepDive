function ChatItem({ title }) {
  return (
    <button
      className="w-full text-left px-3 py-2 rounded-lg hover:bg-zinc-800 transition"
    >
      {title}
    </button>
  );
}

export default ChatItem;