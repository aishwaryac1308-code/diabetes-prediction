document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const result = document.getElementById('result');
    const diabetesType = document.getElementById('diabetesType');
    const predictionText = document.getElementById('predictionText');
    const probabilityText = document.getElementById('probabilityText');
    const saveButton = document.getElementById('saveButton');
    const error = document.getElementById('error');
    const loader = document.getElementById('loader');
    const errorMessage = document.querySelector('.error-message');

    let lastPrediction = null;

    const validationRules = {
        pregnancies: { min: 0, max: Infinity, type: 'integer' },
        glucose: { min: 0, max: 300, type: 'float' },
        blood_pressure: { min: 0, max: 200, type: 'float' },
        skin_thickness: { min: 0, max: 100, type: 'float' },
        insulin: { min: 0, max: 1000, type: 'float' },
        bmi: { min: 0, max: 100, type: 'float' },
        diabetes_pedigree: { min: 0, max: 10, type: 'float' },
        age: { min: 0, max: 120, type: 'integer' }
    };

    const validateInput = (name, value) => {
        const rules = validationRules[name];
        const numValue = rules.type === 'integer' ? parseInt(value) : parseFloat(value);
        
        if (isNaN(numValue)) {
            return `${name} must be a valid number`;
        }
        
        if (rules.type === 'integer' && !Number.isInteger(numValue)) {
            return `${name} must be a whole number`;
        }
        
        if (numValue < rules.min || numValue > rules.max) {
            return `${name} must be between ${rules.min} and ${rules.max}`;
        }
        
        return null;
    };

    const showError = (message) => {
        error.querySelector('.error-message').textContent = message;
        error.classList.remove('hidden');
        // Auto-hide error after 5 seconds
        setTimeout(() => {
            hideError();
        }, 5000);
    };

    const hideError = () => {
        error.classList.add('hidden');
    };

    const showLoader = () => {
        loader.classList.remove('hidden');
        form.classList.add('hidden');
        result.classList.add('hidden');
        error.classList.add('hidden');
    };

    const hideLoader = () => {
        loader.classList.add('hidden');
        form.classList.remove('hidden');
    };
    
    const handleNetworkError = () => {
        const connectionError = document.getElementById('connectionError');
        connectionError.classList.remove('hidden');
        hideLoader();
    };

    const showRecommendations = (recommendations) => {
        const recommendationsContainer = document.getElementById('recommendations');
        const medicalList = document.getElementById('medicalRecommendations');
        const lifestyleList = document.getElementById('lifestyleRecommendations');
        const monitoringList = document.getElementById('monitoringRecommendations');
        const urgencyIndicator = document.getElementById('urgencyIndicator');

        // Clear previous recommendations
        medicalList.innerHTML = '';
        lifestyleList.innerHTML = '';
        monitoringList.innerHTML = '';

        // Set container risk level class
        recommendationsContainer.className = 'recommendations-container glass-card risk-' + recommendations.urgency_level.toLowerCase();

        // Add medical recommendations with animation delay
        recommendations.medical.forEach((rec, index) => {
            const li = document.createElement('li');
            li.textContent = rec;
            li.style.animation = `slideIn 0.5s ease forwards ${index * 0.1}s`;
            li.style.opacity = '0';
            medicalList.appendChild(li);
        });

        // Add lifestyle recommendations with animation delay
        recommendations.lifestyle.forEach((rec, index) => {
            const li = document.createElement('li');
            li.textContent = rec;
            li.style.animation = `slideIn 0.5s ease forwards ${index * 0.1}s`;
            li.style.opacity = '0';
            lifestyleList.appendChild(li);
        });

        // Add monitoring recommendations with animation delay
        recommendations.monitoring.forEach((rec, index) => {
            const li = document.createElement('li');
            li.textContent = rec;
            li.style.animation = `slideIn 0.5s ease forwards ${index * 0.1}s`;
            li.style.opacity = '0';
            monitoringList.appendChild(li);
        });

        // Set urgency level with appropriate styling
        urgencyIndicator.textContent = recommendations.urgency_message;
        urgencyIndicator.className = 'urgency-indicator urgency-' + recommendations.urgency_level.toLowerCase();

        // Show recommendations container
        document.getElementById('recommendations').classList.remove('hidden');
    };

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        hideError();

        const formData = new FormData(form);
        const data = {};
        let hasErrors = false;

        // Map form field names to API expected names
        const fieldMapping = {
            'pregnancies': 'Pregnancies',
            'glucose': 'Glucose',
            'blood_pressure': 'BloodPressure',
            'skin_thickness': 'SkinThickness',
            'insulin': 'Insulin',
            'bmi': 'BMI',
            'diabetes_pedigree': 'DiabetesPedigreeFunction',
            'age': 'Age'
        };

        for (const [name, value] of formData.entries()) {
            const apiFieldName = fieldMapping[name];
            if (!apiFieldName) {
                showError(`Unknown field: ${name}`);
                hasErrors = true;
                break;
            }

            const error = validateInput(name, value);
            if (error) {
                showError(error);
                hasErrors = true;
                break;
            }
            data[apiFieldName] = validationRules[name].type === 'integer' ? parseInt(value) : parseFloat(value);
        }

        if (hasErrors) return;

        showLoader();

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'application/json'
                },
                body: JSON.stringify(data)
            });

            if (!response.ok) {
                const errorData = await response.json();
                if (response.status === 400 && errorData.details) {
                    throw new Error(Array.isArray(errorData.details) ? errorData.details.join('\n') : errorData.details);
                }
                throw new Error(errorData.error || 'An error occurred while processing your request');
            }

            const prediction = await response.json();
            
            if (!prediction || typeof prediction !== 'object') {
                throw new Error('Invalid response from server');
            }

            lastPrediction = { ...data, ...prediction };

            // Display diabetes type
            diabetesType.textContent = `Predicted Type: ${prediction.diabetes_type}`;
            diabetesType.className = 'diabetes-type';
            
            // Set risk level class and text
            predictionText.className = 'risk-level ' + prediction.risk_level.toLowerCase().replace(' ', '-');
            predictionText.textContent = `Risk Level: ${prediction.risk_level}`;
            
            // Set probability text with confidence
            probabilityText.textContent = `Probability: ${(prediction.probability * 100).toFixed(1)}%`;
            probabilityText.innerHTML += `<br>Confidence: ${prediction.confidence}`;
            
            // Show results with animation
            result.classList.remove('hidden');
            result.classList.add('show');
            saveButton.classList.remove('hidden');

            // Show recommendations if available
            if (prediction.recommendations) {
                showRecommendations(prediction.recommendations);
            }

            hideLoader();
            
            // Scroll to results
            result.scrollIntoView({ behavior: 'smooth' });

        } catch (error) {
            hideLoader();
            if (error.name === 'TypeError' || error.message.includes('Failed to fetch')) {
                handleNetworkError();
            } else {
                showError(error.message || 'An unexpected error occurred');
            }
            console.error('Error during prediction:', error);
        }
    });

    saveButton.addEventListener('click', async () => {
        if (!lastPrediction) return;

        try {
            showLoader();
            saveButton.disabled = true;
            
            const response = await fetch('/api/save', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(lastPrediction)
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.error || 'Failed to save record');
            }

            saveButton.textContent = 'Saved Successfully!';
            saveButton.classList.add('success');
            hideError();

        } catch (error) {
            saveButton.disabled = false;
            showError(error.message);
        } finally {
            hideLoader();
        }
    });

    // Reset save button on new form submission
    form.addEventListener('input', () => {
        saveButton.textContent = 'Save Record';
        saveButton.disabled = false;
        result.classList.add('hidden');
        hideError();
    });
});

// ===============================
// CHATBOT FRONT-END LOGIC
// ===============================
document.addEventListener("DOMContentLoaded", function () {
    const sendBtn = document.getElementById("send-btn");
    const chatInput = document.getElementById("chat-input");
    const chatBody = document.getElementById("chat-body");

    if (!sendBtn) return;  // prevents errors if chatbot is not loaded

    sendBtn.addEventListener("click", sendMessage);
    chatInput.addEventListener("keypress", function (e) {
        if (e.key === "Enter") sendMessage();
    });

    function appendMessage(sender, text) {
        const messageElem = document.createElement("p");
        messageElem.innerHTML = `<strong>${sender}:</strong> ${text}`;
        chatBody.appendChild(messageElem);
        chatBody.scrollTop = chatBody.scrollHeight;
    }

    function sendMessage() {
        const message = chatInput.value.trim();
        if (message === "") return;

        appendMessage("You", message);
        chatInput.value = "";

        fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: message })
        })
            .then(response => response.json())
            .then(data => {
                appendMessage("Bot", data.reply);
            })
            .catch(error => {
                appendMessage("Bot", "Error connecting to server.");
            });
    }
});
