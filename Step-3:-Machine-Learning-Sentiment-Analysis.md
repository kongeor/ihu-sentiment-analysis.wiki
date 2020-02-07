# Σαουλίδης Θεοχάρης
## Εξήγηση βήματος
Σε αυτό το βήμα θα γίνει εκπαίδευση μοντέλων για να δούμε ποιο είναι το καλύτερο για τα δεδομένα μας. Θα χρησιμοποιήσουμε GloVe word embeddings(100 διαστάσεων) για να αναπαραστήσουμε τα δεδομένα σε vectors με αριθμητική μορφή. Έπειτα αυτά θα περάσουν έως input στα μοντέλα μας για να εκπαιδευτούν.
## Dataset
Τα pre-tagged δεδομένα(δεδομένα που έχουν ήδη το output sentiment που θα θέλουμε να κάνουμε predict) που θα χρησιμοποιηθούν είναι από το dataset [Twitter sentiment analysis](https://www.kaggle.com/c/twitter-sentiment-analysis2/data) και έχει χωρισμένα τα train απο τα test data. Βλέπουμε ότι το train αρχείο έχει 99989 tweets και στην δίπλα στήλη έχει χωρισμένο το sentiment σε 0 για negative και 1 για positive.
Χρησιμοποιώντας την βιβλιοθήκη Pandas(Python Data Analysis Library) της python μπορούμε να φορτώσουμε το αρχείο.

`import pandas as pd` Import βιβλιοθήκης <br>
`data = pd.read_csv(r"OurPath\train.csv", encoding="iso-8859-1")` Φόρτωμα αρχείου και αποθήκευση σε μεταβλητή 

### Pre-Process
Βλέπουμε ότι στο dataset υπάρχουν '@' οπότε μπορούμε να τα βγάλουμε. Επίσης μπορούμε να βγάλουμε και τα πολλαπλά κενά εάν υπάρχουν. Η βιβλιοθήκη re (Regular expression) μας βοηθάει να κάνουμε τέτοιου είδους επεξεργασία στα δεδομένα μας. Η κάθε pre-process διαφέρει ανάλογα με τα δεδομένα που δουλεύουμε. Στην περίπτωση μας επειδή έχουμε να κάνουμε με tweets το '@' πρέπει να φύγει. Αποθηκεύουμε τα processed σε μια νέα μεταβλητή(X_train)<br>
Έπειτα βάζουμε τους στόχους που θέλουμε να έχει το δίκτυο μας, δηλαδή το sentiment, σε μια άλλη μεταβλητή(y_train). <br>

## Embedding Layer
Θα χρησιμοποιήσουμε την κλάση Tokenizer (keras.preprocessing.text) για να διαχωρίσουμε τις λέξεις (Tokenization) και να δημιουργήσουμε ένα λεξικό word-index. Στο λεξικό word-index, κάθε λέξη που υπάρχει στα δεδομένα μας χρησιμοποιείται ως key, ενώ ένα αντίστοιχο μοναδικό index χρησιμοποιείται ως τιμή για το key.<br>
Παρόμοιες λέξεις σημασίας τείνουν να αντιπροσωπεύονται με παρόμοιους φορείς. Αυτό είναι ένα ενδιαφέρον πράγμα που με τη χρήση pretrained embeddings όπως το GloVe μπορούμε να εκμεταλλευτούμε. Το GloVe (Global Vectors for Word Representation) έχει pre-trained word vectors από το Twitter με 2 δισεκατομμύρια tweets, 27 δισεκατομμύρια tokens και 4 μεγέθη vector κλάσεων. Εμείς πήραμε το 100d που βρίσκεται [εδώ.](http://nlp.stanford.edu/data/glove.twitter.27B.zip)

## Simple Deep Neural Network
Το πρώτο μοντέλο που θα χρησιμοποιήσουμε είναι ένα απλό deep neural network. Πρώτα δημιουργούμε ένα Sequential() μοντέλο `model = Sequential()`και μετά δημιουργούμε το Embedding layer με input length 100 (επειδή αυτό ορίσαμε στο προηγούμενο βήμα, και το output vector θα είναι επίσης 100. Oι λέξεις στο λεξικό μας είναι 96352 και επειδή έχουμε τον embedding πίνακα(ο οποίος έχει 96352 γραμμές, κάθε μία για κάθε λέξη του λεξικού μας) τον βάζουμε σαν όρισμα στην εντολή.
`model.add(Embedding(96352, 100, weights=[embedding_matrix], input_length=100, trainable=False))` <br>
Έπειτα προσθέτουμε ένα Flatten layer γιατί συνδέουμε το Embedding layer με το Dense layer. Στην ουσία κάνουμε το input σε μια καλύτερη μορφή για το επόμενο layer που είναι το τελευταίο. 

Εφόσον υπάρχουν 96352 λέξεις στα δεδομένα μας και κάθε λέξη αντιπροσωπεύεται ως ένα 100 διαστάσεων διάνυσμα, ο αριθμός του trainable parameter θα είναι 92547x100 στο embedding layer. Στο επίπεδο Flatten, απλά πολλαπλασιάζουμε σειρές και στήλες. Τέλος στο Dense στρώμα ο αριθμός παραμέτρων είναι 10001 (10000 από το embedding layer + 1).
Την δομή του μοντέλου μπορούμε να την δούμε στην παρακάτω εικόνα: <br> <br>
![](https://github.com/kongeor/ihu-sentiment-analysis/blob/master/SimpleModelSummary.JPG)




 

