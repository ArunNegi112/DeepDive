import NewChatButton from "./NewChat";
import ChatHistory from "./ChatHistory";

function Sidebar({ history, onNewChat, onLogout }) {
  return (
    <aside className="w-72 h-screen border-r flex flex-col p-4 text-gray-300">

      <h1 className="text-2xl font-bold mb-6">
        DeepDive
      </h1>

      <NewChatButton onClick={onNewChat} />

      <div className="flex-1 overflow-y-auto">
        <ChatHistory history={history} />
      </div>

      <div className="border-t pt-4 flex items-center justify-between">
        <span>👤 Profile</span>
        <button
          onClick={onLogout}
          className="text-sm text-gray-400 hover:text-white"
        >
          Log out
        </button>
      </div>

    </aside>
  );
}

export default Sidebar;