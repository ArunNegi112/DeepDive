function NewChatButton({ onClick }) {
  return (
    <button
      onClick={onClick}
      className="
      w-full
      py-3
      rounded-xl
      border-2
      border-black
      hover:bg-black
      transition"
    >
      + New Chat
    </button>
  );
}

export default NewChatButton;