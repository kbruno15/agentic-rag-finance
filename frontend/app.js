const { createApp } = Vue;

createApp({
  data() {
    return {
      backendBaseUrl: "http://localhost:8000",

      mode: "agentic",

      newTransaction: {
        amount: null,
        category: "",
        type: "expense",
      },

      transactions: [
        { amount: 25000, category: "Salary", type: "income" },
        { amount: 2500, category: "Food", type: "expense" },
        { amount: 1200, category: "Transport", type: "expense" },
      ],

      userQuestion: "",
      chatMessages: [
        {
          role: "assistant",
          text: "Hello. I can help with financial guidance using either the baseline RAG system or the agentic RAG system.",
        },
      ],
    };
  },

  computed: {
    totalIncome() {
      return this.transactions
        .filter((t) => t.type === "income")
        .reduce((sum, t) => sum + t.amount, 0);
    },

    totalExpenses() {
      return this.transactions
        .filter((t) => t.type === "expense")
        .reduce((sum, t) => sum + t.amount, 0);
    },

    balance() {
      return this.totalIncome - this.totalExpenses;
    },

    categoryTotals() {
      const totals = {};
      for (const txn of this.transactions) {
        if (txn.type === "expense") {
          totals[txn.category] = (totals[txn.category] || 0) + txn.amount;
        }
      }
      return totals;
    },
  },

  methods: {
    formatCurrency(value) {
      return new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: "USD",
      }).format(value || 0);
    },

    addTransaction() {
      if (!this.newTransaction.amount || !this.newTransaction.category || !this.newTransaction.type) {
        return;
      }

      this.transactions.push({
        amount: Number(this.newTransaction.amount),
        category: this.newTransaction.category.trim(),
        type: this.newTransaction.type,
      });

      this.newTransaction = {
        amount: null,
        category: "",
        type: "expense",
      };
    },

    async sendMessage() {
      const question = this.userQuestion.trim();
      if (!question) return;

      this.chatMessages.push({
        role: "user",
        text: question,
      });

      this.userQuestion = "";

      const endpoint =
        this.mode === "baseline" ? "/ask-baseline" : "/ask-agentic";

      try {
        const response = await fetch(`${this.backendBaseUrl}${endpoint}`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question,
            transactions: this.transactions,
          }),
        });

        if (!response.ok) {
          throw new Error(`Backend error: ${response.status}`);
        }

        const data = await response.json();

        this.chatMessages.push({
          role: "assistant",
          text: data.answer,
        });
      } catch (error) {
        console.error(error);

        this.chatMessages.push({
          role: "assistant",
          text: "Sorry, I could not connect to the backend.",
        });
      }
    },
  },
}).mount("#app");