import matplotlib.pyplot as plt

labels = ['Positif', 'Negatif']
sizes = [3253, 1911]

plt.figure(figsize=(6,6))
plt.pie(sizes, labels=labels, autopct='%1.1f%%')
plt.title('Visualisasi Sentimen Pengguna FLOQ')
plt.show()